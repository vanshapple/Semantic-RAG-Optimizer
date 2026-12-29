from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
from typing import Any

import numpy as np

from .config import OptimizerConfig
from .db import bump_corpus_version, utc_now_iso
from .embeddings import get_embedding_service, vector_to_blob
from .schemas import DocumentCreate, DocumentSummary


def estimate_tokens(text: str) -> int:
    # ~1.3 tokens per whitespace word is a reliable approximation for English technical text.
    words = len(text.split())
    return max(1, int(round(words * 1.32)))


def chunk_text(text: str, chunk_size: int = 480, chunk_overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent) <= chunk_size:
                    units.append(sent)
                else:
                    # Hard wrap overly long single sentences
                    step = max(80, chunk_size - chunk_overlap)
                    for i in range(0, len(sent), step):
                        units.append(sent[i : i + chunk_size].strip())

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        candidate = f"{current}\n\n{unit}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            overlap_tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            if overlap_tail and len(overlap_tail) + len(unit) + 2 <= chunk_size:
                # Start overlap on a clean word boundary when possible
                space_idx = overlap_tail.find(" ")
                if 0 < space_idx < len(overlap_tail) - 10:
                    overlap_tail = overlap_tail[space_idx + 1 :]
                current = f"{overlap_tail} {unit}".strip()
            else:
                current = unit

    if current:
        chunks.append(current)

    return chunks


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip(), "pdf"
    if lower.endswith(".md") or lower.endswith(".markdown"):
        return raw_bytes.decode("utf-8", errors="replace"), "markdown"
    if lower.endswith(".json"):
        parsed = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        return json.dumps(parsed, indent=2), "json"
    return raw_bytes.decode("utf-8", errors="replace"), "text"


def ingest_document(
    conn: sqlite3.Connection,
    doc: DocumentCreate,
    cfg: OptimizerConfig,
    invalidate_cache: bool = True,
) -> DocumentSummary:
    content_hash = hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
    chunks = chunk_text(
        doc.content,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if not chunks:
        raise ValueError("Document produced no non-empty chunks.")

    embedder = get_embedding_service(cfg.embedding_model)
    vectors = embedder.embed_texts(chunks)
    now = utc_now_iso()

    cur = conn.execute(
        """
        INSERT INTO documents (title, source_type, content, content_hash, metadata_json, chunk_count, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc.title.strip(),
            doc.source_type,
            doc.content,
            content_hash,
            json.dumps(doc.metadata),
            len(chunks),
            now,
        ),
    )
    doc_id = int(cur.lastrowid)

    for idx, (chunk_str, vec) in enumerate(zip(chunks, vectors)):
        norm = float(np.linalg.norm(vec))
        conn.execute(
            """
            INSERT INTO chunks (document_id, chunk_index, content, token_count, embedding, norm, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                idx,
                chunk_str,
                estimate_tokens(chunk_str),
                vector_to_blob(vec),
                norm,
                json.dumps({"title": doc.title.strip(), "chunk_index": idx}),
            ),
        )

    if invalidate_cache:
        bump_corpus_version(conn)

    return DocumentSummary(
        id=doc_id,
        title=doc.title.strip(),
        source_type=doc.source_type,
        chunk_count=len(chunks),
        char_count=len(doc.content),
        metadata=doc.metadata,
        created_at=now,
    )


def list_documents(conn: sqlite3.Connection) -> list[DocumentSummary]:
    rows = conn.execute(
        """
        SELECT id, title, source_type, LENGTH(content) AS char_count, metadata_json, chunk_count, created_at
        FROM documents
        ORDER BY id ASC
        """
    ).fetchall()
    return [
        DocumentSummary(
            id=int(r["id"]),
            title=str(r["title"]),
            source_type=str(r["source_type"]),
            chunk_count=int(r["chunk_count"]),
            char_count=int(r["char_count"]),
            metadata=json.loads(r["metadata_json"]),
            created_at=str(r["created_at"]),
        )
        for r in rows
    ]


def delete_document(conn: sqlite3.Connection, document_id: int) -> bool:
    cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    if cur.rowcount > 0:
        bump_corpus_version(conn)
        return True
    return False
