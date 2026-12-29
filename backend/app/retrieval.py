from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np

from .embeddings import blob_to_vector
from .schemas import Citation


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    document_title: str
    chunk_index: int
    content: str
    token_count: int
    similarity: float


def retrieve_top_k(
    conn: sqlite3.Connection,
    query_vec: np.ndarray,
    top_k: int = 4,
) -> list[RetrievedChunk]:
    rows = conn.execute(
        """
        SELECT c.id AS chunk_id,
               c.document_id,
               d.title AS document_title,
               c.chunk_index,
               c.content,
               c.token_count,
               c.embedding,
               c.norm
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        """
    ).fetchall()

    if not rows:
        return []

    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return []
    q_unit = query_vec / q_norm

    dim = len(q_unit)
    valid_rows = []
    vectors = []
    for row in rows:
        vec = blob_to_vector(row["embedding"])
        if len(vec) != dim:
            continue
        norm = float(row["norm"]) or float(np.linalg.norm(vec))
        if norm == 0.0:
            continue
        vectors.append(vec / norm)
        valid_rows.append(row)

    if not vectors:
        return []

    matrix = np.vstack(vectors)
    scores = matrix @ q_unit
    k = min(top_k, len(valid_rows))
    top_indices = np.argsort(scores)[::-1][:k]

    results: list[RetrievedChunk] = []
    for idx in top_indices:
        row = valid_rows[int(idx)]
        results.append(
            RetrievedChunk(
                chunk_id=int(row["chunk_id"]),
                document_id=int(row["document_id"]),
                document_title=str(row["document_title"]),
                chunk_index=int(row["chunk_index"]),
                content=str(row["content"]),
                token_count=int(row["token_count"]),
                similarity=round(float(scores[int(idx)]), 4),
            )
        )
    return results


def chunks_to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, ch in enumerate(chunks, start=1):
        snippet = ch.content.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:217].rstrip() + "..."
        citations.append(
            Citation(
                citation_id=idx,
                document_id=ch.document_id,
                document_title=ch.document_title,
                chunk_id=ch.chunk_id,
                chunk_index=ch.chunk_index,
                similarity=ch.similarity,
                snippet=snippet,
            )
        )
    return citations
