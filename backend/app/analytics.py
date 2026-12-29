from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from .benchmark import get_benchmark_run, list_benchmark_runs
from .db import get_corpus_version, load_config


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def get_analytics_overview(conn: sqlite3.Connection) -> dict[str, Any]:
    cfg = load_config(conn)
    corpus_version = get_corpus_version(conn)

    doc_stats = conn.execute(
        "SELECT COUNT(*) AS docs, COALESCE(SUM(chunk_count), 0) AS chunks FROM documents"
    ).fetchone()
    cache_stats = conn.execute(
        "SELECT COUNT(*) AS entries, COALESCE(SUM(hit_count), 0) AS hits FROM semantic_cache WHERE corpus_version = ?",
        (corpus_version,),
    ).fetchone()

    query_rows = conn.execute(
        """
        SELECT id, pipeline_mode, query_text, route_decision, route_reason, model_used,
               cache_hit, cache_similarity, matched_cache_query, retrieval_top_score,
               complexity_score, latency_ms, input_tokens, output_tokens,
               estimated_cost_usd, created_at
        FROM query_logs
        ORDER BY id DESC
        LIMIT 200
        """
    ).fetchall()

    route_counts = Counter()
    latencies_by_mode: dict[str, list[float]] = defaultdict(list)
    latencies_by_route: dict[str, list[float]] = defaultdict(list)
    cost_by_mode: dict[str, float] = defaultdict(float)
    query_scatter: list[dict[str, Any]] = []

    for r in query_rows:
        mode = str(r["pipeline_mode"])
        route = str(r["route_decision"])
        lat = float(r["latency_ms"])
        cost = float(r["estimated_cost_usd"])
        route_counts[route] += 1
        latencies_by_mode[mode].append(lat)
        latencies_by_route[route].append(lat)
        cost_by_mode[mode] += cost
        query_scatter.append(
            {
                "id": int(r["id"]),
                "query_text": str(r["query_text"]),
                "pipeline_mode": mode,
                "route_decision": route,
                "complexity_score": float(r["complexity_score"]),
                "retrieval_top_score": float(r["retrieval_top_score"]),
                "latency_ms": lat,
                "estimated_cost_usd": cost,
                "cache_hit": bool(r["cache_hit"]),
            }
        )

    runs = list_benchmark_runs(conn)
    latest_benchmark = None
    category_quality: list[dict[str, Any]] = []
    cache_probe_details: list[dict[str, Any]] = []
    routing_breakdown_benchmark: list[dict[str, Any]] = []

    if runs:
        full_run = get_benchmark_run(conn, runs[0].id)
        if full_run is not None:
            latest_benchmark = full_run.summary.model_dump()
            latest_benchmark["run_id"] = full_run.id
            latest_benchmark["run_name"] = full_run.name
            latest_benchmark["created_at"] = full_run.created_at

            cat_groups: dict[str, list[Any]] = defaultdict(list)
            route_counter = Counter()
            for item in full_run.results:
                cat_groups[item.category].append(item)
                route_counter[item.optimized_route] += 1
                if item.optimized_cache_hit or item.is_cache_probe:
                    cache_probe_details.append(
                        {
                            "question_id": item.question_id,
                            "question_text": item.question_text,
                            "is_cache_probe": item.is_cache_probe,
                            "cache_hit": item.optimized_cache_hit,
                            "similarity": item.optimized_cache_similarity,
                            "matched_query": item.optimized_matched_query,
                            "cache_correct": item.optimized_cache_correct,
                            "route": item.optimized_route,
                        }
                    )

            for cat, items in cat_groups.items():
                category_quality.append(
                    {
                        "category": cat,
                        "count": len(items),
                        "baseline_quality": round(
                            sum(x.baseline_quality for x in items) / len(items), 4
                        ),
                        "optimized_quality": round(
                            sum(x.optimized_quality for x in items) / len(items), 4
                        ),
                        "baseline_avg_cost": round(
                            sum(x.baseline_cost_usd for x in items) / len(items), 6
                        ),
                        "optimized_avg_cost": round(
                            sum(x.optimized_cost_usd for x in items) / len(items), 6
                        ),
                    }
                )

            total_b = max(1, full_run.total_questions)
            for route_name in ["cache_hit", "fast_tier", "strong_tier"]:
                cnt = route_counter.get(route_name, 0)
                routing_breakdown_benchmark.append(
                    {
                        "route": route_name,
                        "count": cnt,
                        "percentage": round((cnt / total_b) * 100.0, 1),
                    }
                )

    return {
        "corpus": {
            "documents": int(doc_stats["docs"]),
            "chunks": int(doc_stats["chunks"]),
            "corpus_version": corpus_version,
        },
        "cache": {
            "active_entries": int(cache_stats["entries"]),
            "total_hits": int(cache_stats["hits"]),
            "similarity_threshold": cfg.cache_similarity_threshold,
            "enabled": cfg.cache_enabled,
        },
        "live_queries": {
            "total_logged": len(query_rows),
            "route_counts": dict(route_counts),
            "latency_by_mode": {
                m: _percentiles(vals) for m, vals in latencies_by_mode.items()
            },
            "latency_by_route": {
                rt: _percentiles(vals) for rt, vals in latencies_by_route.items()
            },
            "cost_by_mode_usd": {
                m: round(v, 6) for m, v in cost_by_mode.items()
            },
            "scatter_points": query_scatter[:80],
        },
        "latest_benchmark": latest_benchmark,
        "category_quality": category_quality,
        "routing_breakdown_benchmark": routing_breakdown_benchmark,
        "cache_probe_details": cache_probe_details,
    }
