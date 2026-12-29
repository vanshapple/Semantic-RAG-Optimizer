from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .config import OptimizerConfig
from .db import get_corpus_version, utc_now_iso
from .embeddings import blob_to_vector, vector_to_blob
from .schemas import CacheEntrySummary, Citation

QUALIFIER_GROUPS = (
    {"free", "pro", "enterprise"},
    {"viewer", "operator", "admin"},
    {"read", "write"},
    {"p50", "p95", "p99"},
    {"v1", "v2", "v3"},
)


def _has_qualifier_mismatch(query_a: str, query_b: str) -> bool:
    """Prevent semantic collisions when two prompts differ on explicit numbers or tier qualifiers."""
    nums_a = set(re.findall(r"\b\d+(?:\.\d+)?\b", query_a.lower()))
    nums_b = set(re.findall(r"\b\d+(?:\.\d+)?\b", query_b.lower()))
    if nums_a != nums_b and (nums_a or nums_b):
        return True

    tokens_a = set(re.findall(r"[a-z0-9]+", query_a.lower()))
    tokens_b = set(re.findall(r"[a-z0-9]+", query_b.lower()))
    for group in QUALIFIER_GROUPS:
        qa = tokens_a & group
        qb = tokens_b & group
        if qa != qb and (qa or qb):
            return True
    return False


@dataclass
class CacheLookupResult:
    hit: bool
    cache_id: int | None = None
    matched_query: str | None = None
    similarity: float | None = None
    answer_text: str | None = None
    citations: list[Citation] | None = None
    model_tier: str | None = None
    model_name: str | None = None
    retrieval_top_score: float | None = None


def lookup_semantic_cache(
    conn: sqlite3.Connection,
    query_vec: np.ndarray,
    cfg: OptimizerConfig,
    query_text: str = "",
) -> CacheLookupResult:
    if not cfg.cache_enabled:
        return CacheLookupResult(hit=False)

    corpus_version = get_corpus_version(conn)
    rows = conn.execute(
        """
        SELECT id, query_text, query_embedding, query_norm, answer_text, citations_json,
               model_tier, model_name, retrieval_top_score, created_at
        FROM semantic_cache
        WHERE corpus_version = ?
        """,
        (corpus_version,),
    ).fetchall()

    if not rows:
        return CacheLookupResult(hit=False)

    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return CacheLookupResult(hit=False)
    q_unit = query_vec / q_norm

    now = datetime.now(timezone.utc)
    best_row = None
    best_sim = -1.0

    for row in rows:
        created = datetime.fromisoformat(row["created_at"])
        if (now - created).total_seconds() > cfg.cache_ttl_seconds:
            continue
        if query_text and _has_qualifier_mismatch(query_text, str(row["query_text"])):
            continue
        vec = blob_to_vector(row["query_embedding"])
        if len(vec) != len(q_unit):
            continue
        norm = float(row["query_norm"]) or float(np.linalg.norm(vec))
        if norm == 0.0:
            continue
        sim = float(np.dot(vec / norm, q_unit))
        if sim > best_sim:
            best_sim = sim
            best_row = row

    if best_row is not None and best_sim >= cfg.cache_similarity_threshold:
        conn.execute(
            "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = ?",
            (int(best_row["id"]),),
        )
        citations = [
            Citation.model_validate(c)
            for c in json.loads(best_row["citations_json"])
        ]
        return CacheLookupResult(
            hit=True,
            cache_id=int(best_row["id"]),
            matched_query=str(best_row["query_text"]),
            similarity=round(best_sim, 4),
            answer_text=str(best_row["answer_text"]),
            citations=citations,
            model_tier=str(best_row["model_tier"]),
            model_name=str(best_row["model_name"]),
            retrieval_top_score=float(best_row["retrieval_top_score"]),
        )

    return CacheLookupResult(
        hit=False,
        similarity=round(best_sim, 4) if best_sim >= 0.0 else None,
        matched_query=str(best_row["query_text"]) if best_row is not None else None,
    )


def store_semantic_cache(
    conn: sqlite3.Connection,
    query_text: str,
    query_vec: np.ndarray,
    answer_text: str,
    citations: list[Citation],
    model_tier: str,
    model_name: str,
    retrieval_top_score: float,
) -> int:
    corpus_version = get_corpus_version(conn)
    norm = float(np.linalg.norm(query_vec))
    cur = conn.execute(
        """
        INSERT INTO semantic_cache (
            query_text, query_embedding, query_norm, answer_text, citations_json,
            model_tier, model_name, retrieval_top_score, corpus_version, hit_count, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
        """,
        (
            query_text.strip(),
            vector_to_blob(query_vec),
            norm,
            answer_text,
            json.dumps([c.model_dump() for c in citations]),
            model_tier,
            model_name,
            float(retrieval_top_score),
            corpus_version,
            utc_now_iso(),
        ),
    )
    return int(cur.lastrowid)


def list_cache_entries(conn: sqlite3.Connection, limit: int = 100) -> list[CacheEntrySummary]:
    rows = conn.execute(
        """
        SELECT id, query_text, model_tier, model_name, retrieval_top_score, hit_count, corpus_version, created_at
        FROM semantic_cache
        ORDER BY hit_count DESC, id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [
        CacheEntrySummary(
            id=int(r["id"]),
            query_text=str(r["query_text"]),
            model_tier=str(r["model_tier"]),
            model_name=str(r["model_name"]),
            retrieval_top_score=float(r["retrieval_top_score"]),
            hit_count=int(r["hit_count"]),
            corpus_version=int(r["corpus_version"]),
            created_at=str(r["created_at"]),
        )
        for r in rows
    ]


def clear_semantic_cache(conn: sqlite3.Connection) -> int:
    cur = conn.execute("DELETE FROM semantic_cache")
    return int(cur.rowcount)
