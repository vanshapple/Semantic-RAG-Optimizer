from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict

import numpy as np

from .benchmark_data import BENCHMARK_QUESTIONS_50, BenchmarkQuestion
from .cache import clear_semantic_cache
from .config import OptimizerConfig
from .db import utc_now_iso
from .embeddings import cosine_similarity, get_embedding_service
from .pipeline import run_rag_query
from .schemas import (
    BenchmarkQuestionResult,
    BenchmarkRunResponse,
    BenchmarkSummary,
    LatencyPercentiles,
)

EVAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "per", "that", "the", "this", "to",
    "using", "with", "within", "when", "where", "which", "while",
}


def _extract_key_terms(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_.-]+", text.lower())
        if len(tok) > 1 and tok not in EVAL_STOPWORDS
    }


def compute_answer_quality(
    generated_answer: str,
    expected_answer: str,
    has_citations: bool,
    embedder,
) -> float:
    vecs = embedder.embed_texts([generated_answer, expected_answer])
    sem_sim = max(0.0, min(1.0, cosine_similarity(vecs[0], vecs[1])))

    exp_terms = _extract_key_terms(expected_answer)
    gen_terms = _extract_key_terms(generated_answer)
    term_recall = len(exp_terms & gen_terms) / max(1, len(exp_terms))

    has_inline_ref = bool(re.search(r"\[\d+\]", generated_answer))
    citation_score = 1.0 if (has_citations and has_inline_ref) else (0.5 if has_citations else 0.0)

    quality = (0.50 * sem_sim) + (0.35 * term_recall) + (0.15 * citation_score)
    return round(min(1.0, max(0.0, quality)), 4)


def evaluate_cache_hit_correctness(
    question: BenchmarkQuestion,
    matched_query: str | None,
    cached_answer: str,
    question_lookup: dict[int, BenchmarkQuestion],
    embedder,
) -> bool:
    if question.is_cache_probe and question.cache_probe_of is not None:
        target_q = question_lookup.get(question.cache_probe_of)
        if target_q and matched_query and matched_query.strip().lower() == target_q.question_text.strip().lower():
            return True

    vecs = embedder.embed_texts([cached_answer, question.expected_answer])
    sem_sim = cosine_similarity(vecs[0], vecs[1])
    exp_terms = _extract_key_terms(question.expected_answer)
    ans_terms = _extract_key_terms(cached_answer)
    recall = len(exp_terms & ans_terms) / max(1, len(exp_terms))
    return sem_sim >= 0.72 and recall >= 0.35


def _calc_percentiles(values: list[float]) -> LatencyPercentiles:
    if not values:
        return LatencyPercentiles(p50_ms=0.0, p95_ms=0.0, mean_ms=0.0)
    arr = np.asarray(values, dtype=np.float64)
    return LatencyPercentiles(
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        mean_ms=round(float(np.mean(arr)), 2),
    )


def execute_benchmark(
    conn: sqlite3.Connection,
    cfg: OptimizerConfig,
    name: str = "Demo 50-Question Benchmark",
    clear_cache_before_run: bool = True,
) -> BenchmarkRunResponse:
    if clear_cache_before_run:
        clear_semantic_cache(conn)

    embedder = get_embedding_service(cfg.embedding_model)
    questions = BENCHMARK_QUESTIONS_50
    question_lookup = {q.question_id: q for q in questions}

    results: list[BenchmarkQuestionResult] = []
    baseline_latencies: list[float] = []
    optimized_latencies: list[float] = []
    latencies_by_route: dict[str, list[float]] = defaultdict(list)

    baseline_total_cost = 0.0
    optimized_total_cost = 0.0
    cache_hits = 0
    cache_correct_hits = 0
    cache_false_positives = 0
    fast_tier_count = 0
    strong_tier_count = 0

    for q in questions:
        base_resp = run_rag_query(
            conn=conn,
            query=q.question_text,
            cfg=cfg,
            pipeline_mode="baseline",
            bypass_cache=True,
            log_query=False,
        )
        base_quality = compute_answer_quality(
            base_resp.answer,
            q.expected_answer,
            len(base_resp.citations) > 0,
            embedder,
        )

        opt_resp = run_rag_query(
            conn=conn,
            query=q.question_text,
            cfg=cfg,
            pipeline_mode="optimized",
            bypass_cache=False,
            log_query=False,
        )
        opt_quality = compute_answer_quality(
            opt_resp.answer,
            q.expected_answer,
            len(opt_resp.citations) > 0,
            embedder,
        )

        cache_correct: bool | None = None
        if opt_resp.cache_hit:
            cache_hits += 1
            cache_correct = evaluate_cache_hit_correctness(
                question=q,
                matched_query=opt_resp.matched_cache_query,
                cached_answer=opt_resp.answer,
                question_lookup=question_lookup,
                embedder=embedder,
            )
            if cache_correct:
                cache_correct_hits += 1
            else:
                cache_false_positives += 1
        elif opt_resp.route_decision == "fast_tier":
            fast_tier_count += 1
        else:
            strong_tier_count += 1

        baseline_total_cost += base_resp.estimated_cost_usd
        optimized_total_cost += opt_resp.estimated_cost_usd
        baseline_latencies.append(base_resp.latency_ms)
        optimized_latencies.append(opt_resp.latency_ms)
        latencies_by_route[opt_resp.route_decision].append(opt_resp.latency_ms)

        results.append(
            BenchmarkQuestionResult(
                question_id=q.question_id,
                category=q.category,
                question_text=q.question_text,
                expected_answer=q.expected_answer,
                expected_doc_title=q.expected_doc_title,
                is_cache_probe=q.is_cache_probe,
                cache_probe_of=q.cache_probe_of,
                baseline_answer=base_resp.answer,
                baseline_model=base_resp.model_used,
                baseline_latency_ms=base_resp.latency_ms,
                baseline_cost_usd=base_resp.estimated_cost_usd,
                baseline_quality=base_quality,
                optimized_answer=opt_resp.answer,
                optimized_route=opt_resp.route_decision,
                optimized_route_reason=opt_resp.route_reason,
                optimized_model=opt_resp.model_used,
                optimized_cache_hit=opt_resp.cache_hit,
                optimized_cache_similarity=opt_resp.cache_similarity,
                optimized_matched_query=opt_resp.matched_cache_query,
                optimized_cache_correct=cache_correct,
                optimized_latency_ms=opt_resp.latency_ms,
                optimized_cost_usd=opt_resp.estimated_cost_usd,
                optimized_quality=opt_quality,
            )
        )

    total_q = len(results)
    cost_reduction_pct = (
        ((baseline_total_cost - optimized_total_cost) / baseline_total_cost) * 100.0
        if baseline_total_cost > 0
        else 0.0
    )
    cache_hit_rate_pct = (cache_hits / total_q) * 100.0 if total_q else 0.0
    cache_precision_pct = (
        (cache_correct_hits / cache_hits) * 100.0 if cache_hits > 0 else 100.0
    )
    base_avg_q = sum(r.baseline_quality for r in results) / total_q if total_q else 0.0
    opt_avg_q = sum(r.optimized_quality for r in results) / total_q if total_q else 0.0
    quality_retention_pct = (
        (opt_avg_q / base_avg_q) * 100.0 if base_avg_q > 0 else 100.0
    )

    summary = BenchmarkSummary(
        total_questions=total_q,
        baseline_total_cost_usd=round(baseline_total_cost, 6),
        optimized_total_cost_usd=round(optimized_total_cost, 6),
        cost_reduction_pct=round(cost_reduction_pct, 2),
        cache_hits=cache_hits,
        cache_hit_rate_pct=round(cache_hit_rate_pct, 2),
        cache_correct_hits=cache_correct_hits,
        cache_false_positives=cache_false_positives,
        cache_precision_pct=round(cache_precision_pct, 2),
        fast_tier_count=fast_tier_count,
        strong_tier_count=strong_tier_count,
        baseline_avg_quality=round(base_avg_q, 4),
        optimized_avg_quality=round(opt_avg_q, 4),
        quality_retention_pct=round(quality_retention_pct, 2),
        baseline_latency=_calc_percentiles(baseline_latencies),
        optimized_latency=_calc_percentiles(optimized_latencies),
        latency_by_route={
            route: _calc_percentiles(vals) for route, vals in latencies_by_route.items()
        },
    )

    created_at = utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO benchmark_runs (name, created_at, total_questions, config_json, summary_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            name,
            created_at,
            total_q,
            cfg.model_dump_json(),
            summary.model_dump_json(),
        ),
    )
    run_id = int(cur.lastrowid)

    for idx, r in enumerate(results):
        # We store empty citation arrays in summary table unless needed; query logs hold full traces
        conn.execute(
            """
            INSERT INTO benchmark_results (
                run_id, question_id, category, question_text, expected_answer,
                expected_doc_title, is_cache_probe, cache_probe_of,
                baseline_answer, baseline_citations_json, baseline_model,
                baseline_latency_ms, baseline_cost_usd, baseline_quality,
                optimized_answer, optimized_citations_json, optimized_route,
                optimized_route_reason, optimized_model, optimized_cache_hit,
                optimized_cache_similarity, optimized_matched_query,
                optimized_cache_correct, optimized_latency_ms,
                optimized_cost_usd, optimized_quality
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                r.question_id,
                r.category,
                r.question_text,
                r.expected_answer,
                r.expected_doc_title,
                1 if r.is_cache_probe else 0,
                r.cache_probe_of,
                r.baseline_answer,
                "[]",
                r.baseline_model,
                r.baseline_latency_ms,
                r.baseline_cost_usd,
                r.baseline_quality,
                r.optimized_answer,
                "[]",
                r.optimized_route,
                r.optimized_route_reason,
                r.optimized_model,
                1 if r.optimized_cache_hit else 0,
                r.optimized_cache_similarity,
                r.optimized_matched_query,
                None if r.optimized_cache_correct is None else (1 if r.optimized_cache_correct else 0),
                r.optimized_latency_ms,
                r.optimized_cost_usd,
                r.optimized_quality,
            ),
        )

    return BenchmarkRunResponse(
        id=run_id,
        name=name,
        created_at=created_at,
        total_questions=total_q,
        summary=summary,
        results=results,
    )


def list_benchmark_runs(conn: sqlite3.Connection) -> list[BenchmarkRunResponse]:
    rows = conn.execute(
        """
        SELECT id, name, created_at, total_questions, summary_json
        FROM benchmark_runs
        ORDER BY id DESC
        LIMIT 25
        """
    ).fetchall()
    return [
        BenchmarkRunResponse(
            id=int(r["id"]),
            name=str(r["name"]),
            created_at=str(r["created_at"]),
            total_questions=int(r["total_questions"]),
            summary=BenchmarkSummary.model_validate(json.loads(r["summary_json"])),
            results=[],
        )
        for r in rows
    ]


def get_benchmark_run(conn: sqlite3.Connection, run_id: int) -> BenchmarkRunResponse | None:
    run_row = conn.execute(
        """
        SELECT id, name, created_at, total_questions, summary_json
        FROM benchmark_runs
        WHERE id = ?
        """,
        (run_id,),
    ).fetchone()
    if run_row is None:
        return None

    res_rows = conn.execute(
        """
        SELECT * FROM benchmark_results
        WHERE run_id = ?
        ORDER BY question_id ASC
        """,
        (run_id,),
    ).fetchall()

    results = [
        BenchmarkQuestionResult(
            question_id=int(r["question_id"]),
            category=str(r["category"]),
            question_text=str(r["question_text"]),
            expected_answer=str(r["expected_answer"]),
            expected_doc_title=str(r["expected_doc_title"]),
            is_cache_probe=bool(r["is_cache_probe"]),
            cache_probe_of=int(r["cache_probe_of"]) if r["cache_probe_of"] is not None else None,
            baseline_answer=str(r["baseline_answer"]),
            baseline_model=str(r["baseline_model"]),
            baseline_latency_ms=float(r["baseline_latency_ms"]),
            baseline_cost_usd=float(r["baseline_cost_usd"]),
            baseline_quality=float(r["baseline_quality"]),
            optimized_answer=str(r["optimized_answer"]),
            optimized_route=str(r["optimized_route"]),
            optimized_route_reason=str(r["optimized_route_reason"]),
            optimized_model=str(r["optimized_model"]),
            optimized_cache_hit=bool(r["optimized_cache_hit"]),
            optimized_cache_similarity=float(r["optimized_cache_similarity"]) if r["optimized_cache_similarity"] is not None else None,
            optimized_matched_query=str(r["optimized_matched_query"]) if r["optimized_matched_query"] is not None else None,
            optimized_cache_correct=None if r["optimized_cache_correct"] is None else bool(r["optimized_cache_correct"]),
            optimized_latency_ms=float(r["optimized_latency_ms"]),
            optimized_cost_usd=float(r["optimized_cost_usd"]),
            optimized_quality=float(r["optimized_quality"]),
        )
        for r in res_rows
    ]

    return BenchmarkRunResponse(
        id=int(run_row["id"]),
        name=str(run_row["name"]),
        created_at=str(run_row["created_at"]),
        total_questions=int(run_row["total_questions"]),
        summary=BenchmarkSummary.model_validate(json.loads(run_row["summary_json"])),
        results=results,
    )
