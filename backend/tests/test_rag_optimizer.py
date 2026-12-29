from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

os.environ.setdefault("ALLOW_EMBEDDING_FALLBACK", "0")

from app.benchmark import execute_benchmark
from app.config import OptimizerConfig
from app.corpus import seed_demo_corpus_if_empty
from app.db import db_session, get_corpus_version, init_db, load_config
from app.ingestion import chunk_text, ingest_document
from app.main import app
from app.pipeline import run_rag_query
from app.router import compute_query_complexity
from app.schemas import DocumentCreate


def _setup_temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_rag.db"
    init_db(db_file)
    return db_file


def test_chunking_preserves_content() -> None:
    sample = ("Paragraph one has details about rate limits.\n\n" * 12).strip()
    chunks = chunk_text(sample, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 2
    assert all(len(c) <= 200 for c in chunks)


def test_complexity_scorer_distinguishes_factual_vs_complex() -> None:
    simple = "What is the rate limit for Free tier accounts?"
    complex_q = (
        "Compare the pricing and latency trade-offs between the fast tier and strong tier models "
        "and explain how routing confidence interacts with cache precision."
    )
    assert compute_query_complexity(simple) < 0.36
    assert compute_query_complexity(complex_q) >= 0.36


def test_ingest_query_semantic_cache_and_invalidation(tmp_path: Path) -> None:
    db_file = _setup_temp_db(tmp_path)
    cfg = OptimizerConfig(cache_similarity_threshold=0.86)

    with db_session(db_file) as conn:
        ingest_document(
            conn,
            DocumentCreate(
                title="Rate Limit Spec",
                content=(
                    "Free tier accounts receive 60 requests per minute with a burst allowance of 15 requests. "
                    "Enterprise accounts receive 5,000 requests per minute."
                ),
                source_type="markdown",
            ),
            cfg,
        )
        v1 = get_corpus_version(conn)

        first = run_rag_query(
            conn,
            "What is the rate limit for Free tier accounts?",
            cfg,
            pipeline_mode="optimized",
        )
        assert not first.cache_hit
        assert "[1]" in first.answer
        assert len(first.citations) >= 1

        second = run_rag_query(
            conn,
            "What is the Free tier account rate limit?",
            cfg,
            pipeline_mode="optimized",
        )
        assert second.cache_hit
        assert second.route_decision == "cache_hit"
        assert second.estimated_cost_usd == 0.0

        # Near-miss qualifier mismatch ("Enterprise" vs "Free") must NOT collide
        near_miss = run_rag_query(
            conn,
            "What is the Enterprise tier account rate limit?",
            cfg,
            pipeline_mode="optimized",
        )
        assert not near_miss.cache_hit

        # Ingesting a new doc bumps corpus_version and invalidates stale cache entries
        ingest_document(
            conn,
            DocumentCreate(
                title="Addendum",
                content="Enterprise accounts also include dedicated SLA support and custom bursts.",
                source_type="markdown",
            ),
            cfg,
        )
        assert get_corpus_version(conn) == v1 + 1
        after_invalidation = run_rag_query(
            conn,
            "What is the Free tier account rate limit?",
            cfg,
            pipeline_mode="optimized",
        )
        assert not after_invalidation.cache_hit


def test_50_question_benchmark_end_to_end(tmp_path: Path) -> None:
    db_file = _setup_temp_db(tmp_path)
    cfg = load_config_safe(db_file)
    with db_session(db_file) as conn:
        seeded = seed_demo_corpus_if_empty(conn, cfg)
        assert seeded == 8
        run = execute_benchmark(conn, cfg, name="Pytest 50Q Benchmark")
        assert run.total_questions == 50
        assert run.summary.cost_reduction_pct >= 50.0
        assert run.summary.cache_hit_rate_pct == 14.0
        assert run.summary.cache_precision_pct == 100.0
        assert run.summary.quality_retention_pct >= 90.0
        assert run.summary.optimized_latency.p50_ms < run.summary.baseline_latency.p50_ms


def load_config_safe(db_file: Path) -> OptimizerConfig:
    with db_session(db_file) as conn:
        return load_config(conn)


def test_fastapi_endpoints_smoke(tmp_path: Path, monkeypatch) -> None:
    db_file = _setup_temp_db(tmp_path)
    monkeypatch.setattr("app.db.DB_PATH", db_file)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        docs = client.get("/api/documents")
        assert docs.status_code == 200
        assert len(docs.json()) >= 1
