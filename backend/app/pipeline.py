from __future__ import annotations

import json
import sqlite3
import time
from typing import Literal

from .cache import lookup_semantic_cache, store_semantic_cache
from .config import OptimizerConfig
from .db import utc_now_iso
from .embeddings import get_embedding_service
from .generator import generate_cited_answer
from .retrieval import chunks_to_citations, retrieve_top_k
from .router import compute_query_complexity, decide_model_route
from .schemas import QueryResponse


def run_rag_query(
    conn: sqlite3.Connection,
    query: str,
    cfg: OptimizerConfig,
    pipeline_mode: Literal["baseline", "optimized"] = "optimized",
    top_k: int | None = None,
    bypass_cache: bool = False,
    log_query: bool = True,
) -> QueryResponse:
    t0 = time.perf_counter()
    embedder = get_embedding_service(cfg.embedding_model)
    query_vec = embedder.embed_query(query)

    effective_top_k = top_k or cfg.top_k

    # Step 1: Semantic cache lookup (optimized mode only)
    cache_miss_sim: float | None = None
    cache_miss_query: str | None = None
    if pipeline_mode == "optimized" and cfg.cache_enabled and not bypass_cache:
        cache_res = lookup_semantic_cache(conn, query_vec, cfg, query_text=query)
        cache_miss_sim = cache_res.similarity
        cache_miss_query = cache_res.matched_query
        if cache_res.hit and cache_res.answer_text is not None:
            elapsed_ms = round(max(6.0, (time.perf_counter() - t0) * 1000.0), 2)
            complexity = compute_query_complexity(query)
            created_at = utc_now_iso()
            route_reason = (
                f"Semantic cache hit (similarity={cache_res.similarity:.3f} >= "
                f"{cfg.cache_similarity_threshold:.2f})"
            )
            resp = QueryResponse(
                query=query,
                pipeline_mode=pipeline_mode,
                answer=cache_res.answer_text,
                citations=cache_res.citations or [],
                route_decision="cache_hit",
                route_reason=route_reason,
                model_used=f"cache ({cache_res.model_name})",
                cache_hit=True,
                cache_similarity=cache_res.similarity,
                matched_cache_query=cache_res.matched_query,
                retrieval_top_score=cache_res.retrieval_top_score or 0.0,
                complexity_score=complexity,
                latency_ms=elapsed_ms,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                created_at=created_at,
            )
            if log_query:
                _insert_query_log(conn, resp)
            return resp

    # Step 2: Semantic retrieval from SQLite
    chunks = retrieve_top_k(conn, query_vec, top_k=effective_top_k)
    citations = chunks_to_citations(chunks)

    # Step 3: Model routing
    decision = decide_model_route(query, chunks, cfg, pipeline_mode)

    # Step 4: Citation-based generation
    gen_res = generate_cited_answer(
        query=query,
        chunks=chunks,
        citations=citations,
        tier=decision.tier_config,
        cfg=cfg,
    )

    compute_ms = (time.perf_counter() - t0) * 1000.0
    total_latency_ms = round(compute_ms + gen_res.generation_latency_ms, 2)

    # Step 5: Populate semantic cache on optimized cache miss
    if (
        pipeline_mode == "optimized"
        and cfg.cache_enabled
        and not bypass_cache
        and chunks
    ):
        store_semantic_cache(
            conn=conn,
            query_text=query,
            query_vec=query_vec,
            answer_text=gen_res.answer_text,
            citations=citations,
            model_tier=decision.tier_config.tier,
            model_name=decision.tier_config.model_name,
            retrieval_top_score=decision.retrieval_top_score,
        )

    created_at = utc_now_iso()
    resp = QueryResponse(
        query=query,
        pipeline_mode=pipeline_mode,
        answer=gen_res.answer_text,
        citations=citations,
        route_decision=decision.route_decision,
        route_reason=decision.reason,
        model_used=decision.tier_config.model_name,
        cache_hit=False,
        cache_similarity=cache_miss_sim,
        matched_cache_query=cache_miss_query,
        retrieval_top_score=decision.retrieval_top_score,
        complexity_score=decision.complexity_score,
        latency_ms=total_latency_ms,
        input_tokens=gen_res.input_tokens,
        output_tokens=gen_res.output_tokens,
        estimated_cost_usd=gen_res.estimated_cost_usd,
        created_at=created_at,
    )
    if log_query:
        _insert_query_log(conn, resp)
    return resp


def _insert_query_log(conn: sqlite3.Connection, resp: QueryResponse) -> None:
    conn.execute(
        """
        INSERT INTO query_logs (
            pipeline_mode, query_text, route_decision, route_reason, model_used,
            cache_hit, cache_similarity, matched_cache_query, retrieval_top_score,
            complexity_score, latency_ms, input_tokens, output_tokens,
            estimated_cost_usd, citations_json, answer_text, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            resp.pipeline_mode,
            resp.query,
            resp.route_decision,
            resp.route_reason,
            resp.model_used,
            1 if resp.cache_hit else 0,
            resp.cache_similarity,
            resp.matched_cache_query,
            resp.retrieval_top_score,
            resp.complexity_score,
            resp.latency_ms,
            resp.input_tokens,
            resp.output_tokens,
            resp.estimated_cost_usd,
            json.dumps([c.model_dump() for c in resp.citations]),
            resp.answer,
            resp.created_at,
        ),
    )
