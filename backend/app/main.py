from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .analytics import get_analytics_overview
from .benchmark import execute_benchmark, get_benchmark_run, list_benchmark_runs
from .cache import clear_semantic_cache, list_cache_entries
from .config import OptimizerConfig
from .corpus import seed_demo_corpus_if_empty
from .db import (
    db_session,
    get_corpus_version,
    init_db,
    load_config,
    save_config,
)
from .embeddings import get_embedding_service
from .ingestion import (
    delete_document,
    extract_text_from_upload,
    ingest_document,
    list_documents,
)
from .pipeline import run_rag_query
from .schemas import (
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    CacheEntrySummary,
    DocumentCreate,
    DocumentSummary,
    QueryRequest,
    QueryResponse,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    with db_session() as conn:
        cfg = load_config(conn)
        seed_demo_corpus_if_empty(conn, cfg)
        get_embedding_service(cfg.embedding_model)._ensure_loaded()
        if os.getenv("SEED_DEMO_BENCHMARK", "0") == "1":
            cnt = conn.execute("SELECT COUNT(*) AS c FROM benchmark_runs").fetchone()["c"]
            if int(cnt) == 0:
                execute_benchmark(
                    conn=conn,
                    cfg=cfg,
                    name="Demo 50-Question Benchmark",
                    clear_cache_before_run=True,
                )
    yield


app = FastAPI(
    title="Semantic RAG Optimizer",
    description="End-to-end RAG application with semantic caching, configurable model routing, and 50-question benchmark analytics.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    with db_session() as conn:
        cfg = load_config(conn)
        corpus_version = get_corpus_version(conn)
        doc_count = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
        chunk_count = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
        embedder = get_embedding_service(cfg.embedding_model)
        return {
            "status": "ok",
            "embedding_model": cfg.embedding_model,
            "llm_provider": cfg.llm_provider,
            "corpus_version": corpus_version,
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "embedder_ready": embedder is not None,
        }


@app.get("/api/config", response_model=OptimizerConfig)
def get_config() -> OptimizerConfig:
    with db_session() as conn:
        return load_config(conn)


@app.put("/api/config", response_model=OptimizerConfig)
def update_config(new_cfg: OptimizerConfig) -> OptimizerConfig:
    with db_session() as conn:
        # Never overwrite an existing env API key with empty string if omitted
        existing = load_config(conn)
        if not new_cfg.openai_api_key and existing.openai_api_key:
            new_cfg.openai_api_key = existing.openai_api_key
        return save_config(conn, new_cfg)


@app.get("/api/documents", response_model=list[DocumentSummary])
def api_list_documents() -> list[DocumentSummary]:
    with db_session() as conn:
        return list_documents(conn)


@app.post("/api/documents", response_model=DocumentSummary)
def api_create_document(doc: DocumentCreate) -> DocumentSummary:
    with db_session() as conn:
        cfg = load_config(conn)
        try:
            return ingest_document(conn, doc, cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/documents/upload", response_model=DocumentSummary)
async def api_upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
) -> DocumentSummary:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        text, source_type = extract_text_from_upload(file.filename or "upload.txt", raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc

    doc_title = (title or file.filename or "Uploaded Document").strip()
    with db_session() as conn:
        cfg = load_config(conn)
        try:
            return ingest_document(
                conn,
                DocumentCreate(
                    title=doc_title,
                    content=text,
                    source_type=source_type,
                    metadata={"filename": file.filename},
                ),
                cfg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/documents/{document_id}")
def api_delete_document(document_id: int) -> dict[str, Any]:
    with db_session() as conn:
        deleted = delete_document(conn, document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "document_id": document_id}


@app.post("/api/query", response_model=QueryResponse)
def api_run_query(req: QueryRequest) -> QueryResponse:
    with db_session() as conn:
        cfg = load_config(conn)
        return run_rag_query(
            conn=conn,
            query=req.query,
            cfg=cfg,
            pipeline_mode=req.pipeline_mode,
            top_k=req.top_k,
            bypass_cache=req.bypass_cache,
            log_query=True,
        )


@app.post("/api/query/compare")
def api_compare_query(req: QueryRequest) -> dict[str, Any]:
    with db_session() as conn:
        cfg = load_config(conn)
        baseline = run_rag_query(
            conn=conn,
            query=req.query,
            cfg=cfg,
            pipeline_mode="baseline",
            top_k=req.top_k,
            bypass_cache=True,
            log_query=True,
        )
        optimized = run_rag_query(
            conn=conn,
            query=req.query,
            cfg=cfg,
            pipeline_mode="optimized",
            top_k=req.top_k,
            bypass_cache=req.bypass_cache,
            log_query=True,
        )
        cost_saved = baseline.estimated_cost_usd - optimized.estimated_cost_usd
        cost_saved_pct = (
            round((cost_saved / baseline.estimated_cost_usd) * 100.0, 2)
            if baseline.estimated_cost_usd > 0
            else 0.0
        )
        return {
            "baseline": baseline,
            "optimized": optimized,
            "cost_savings_usd": round(cost_saved, 8),
            "cost_savings_pct": cost_saved_pct,
            "latency_delta_ms": round(baseline.latency_ms - optimized.latency_ms, 2),
        }


@app.get("/api/queries")
def api_list_queries(limit: int = 30) -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT id, pipeline_mode, query_text, route_decision, route_reason, model_used,
                   cache_hit, cache_similarity, matched_cache_query, retrieval_top_score,
                   complexity_score, latency_ms, input_tokens, output_tokens,
                   estimated_cost_usd, citations_json, answer_text, created_at
            FROM query_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "pipeline_mode": r["pipeline_mode"],
                "query_text": r["query_text"],
                "route_decision": r["route_decision"],
                "route_reason": r["route_reason"],
                "model_used": r["model_used"],
                "cache_hit": bool(r["cache_hit"]),
                "cache_similarity": r["cache_similarity"],
                "matched_cache_query": r["matched_cache_query"],
                "retrieval_top_score": r["retrieval_top_score"],
                "complexity_score": r["complexity_score"],
                "latency_ms": r["latency_ms"],
                "input_tokens": r["input_tokens"],
                "output_tokens": r["output_tokens"],
                "estimated_cost_usd": r["estimated_cost_usd"],
                "citations": json.loads(r["citations_json"]),
                "answer_text": r["answer_text"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]


@app.get("/api/cache", response_model=list[CacheEntrySummary])
def api_list_cache() -> list[CacheEntrySummary]:
    with db_session() as conn:
        return list_cache_entries(conn)


@app.delete("/api/cache")
def api_clear_cache() -> dict[str, int]:
    with db_session() as conn:
        cleared = clear_semantic_cache(conn)
        return {"cleared": cleared}


@app.get("/api/benchmarks", response_model=list[BenchmarkRunResponse])
def api_list_benchmarks() -> list[BenchmarkRunResponse]:
    with db_session() as conn:
        return list_benchmark_runs(conn)


@app.post("/api/benchmarks/run", response_model=BenchmarkRunResponse)
def api_run_benchmark(req: BenchmarkRunRequest) -> BenchmarkRunResponse:
    with db_session() as conn:
        cfg = load_config(conn)
        return execute_benchmark(
            conn=conn,
            cfg=cfg,
            name=req.name,
            clear_cache_before_run=req.clear_cache_before_run,
        )


@app.get("/api/benchmarks/{run_id}", response_model=BenchmarkRunResponse)
def api_get_benchmark(run_id: int) -> BenchmarkRunResponse:
    with db_session() as conn:
        res = get_benchmark_run(conn, run_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Benchmark run not found.")
        return res


@app.get("/api/analytics")
def api_get_analytics() -> dict[str, Any]:
    with db_session() as conn:
        return get_analytics_overview(conn)


# Serve built React static files when available
_dist_dir = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _dist_dir.exists():
    app.mount("/", StaticFiles(directory=str(_dist_dir), html=True), name="static")
