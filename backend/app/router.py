from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .config import ModelTierConfig, OptimizerConfig
from .retrieval import RetrievedChunk

COMPLEXITY_KEYWORDS = {
    "compare",
    "comparison",
    "contrast",
    "trade-off",
    "tradeoff",
    "trade-offs",
    "tradeoffs",
    "versus",
    "vs",
    "difference",
    "differences",
    "analyze",
    "analyse",
    "explain why",
    "explain how",
    "why does",
    "how do",
    "describe",
    "criteria",
    "mitigation",
    "architecture",
    "interact",
    "interaction",
    "synthesize",
    "evaluate",
    "impact",
    "implications",
    "strategy",
    "recommend",
    "mitigate",
    "failure mode",
    "bottleneck",
    "end-to-end",
    "across",
    "both",
    "relationship",
}


@dataclass
class RouteDecision:
    route_decision: Literal["fast_tier", "strong_tier", "baseline_strong"]
    tier_config: ModelTierConfig
    reason: str
    complexity_score: float
    retrieval_top_score: float


def compute_query_complexity(query: str) -> float:
    """Compute normalized complexity score in [0.0, 1.0] from linguistic & reasoning cues."""
    lower = query.lower().strip()
    words = re.findall(r"[a-z0-9'-]+", lower)
    word_count = len(words)

    # Length contribution (0.0 -> 0.32)
    length_score = min(0.32, max(0.0, (word_count - 6) / 28.0) * 0.32)

    # Multi-hop / analytical keyword hits (0.0 -> 0.45)
    keyword_hits = sum(1 for kw in COMPLEXITY_KEYWORDS if kw in lower)
    keyword_score = min(0.45, keyword_hits * 0.22)

    # Compound structure cues (multiple clauses, conjunctions, multi-part questions)
    clause_cues = lower.count(" and ") + lower.count(",") + lower.count(";") + max(0, lower.count("?") - 1)
    clause_score = min(0.23, clause_cues * 0.10)

    total = min(1.0, length_score + keyword_score + clause_score)
    return round(total, 4)


def decide_model_route(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    cfg: OptimizerConfig,
    pipeline_mode: Literal["baseline", "optimized"],
) -> RouteDecision:
    top_score = retrieved_chunks[0].similarity if retrieved_chunks else 0.0
    second_score = retrieved_chunks[1].similarity if len(retrieved_chunks) > 1 else 0.0
    complexity = compute_query_complexity(query)

    if pipeline_mode == "baseline":
        return RouteDecision(
            route_decision="baseline_strong",
            tier_config=cfg.strong_tier,
            reason="Baseline pipeline routes all uncached queries to strong tier",
            complexity_score=complexity,
            retrieval_top_score=round(top_score, 4),
        )

    if not cfg.routing_enabled:
        return RouteDecision(
            route_decision="strong_tier",
            tier_config=cfg.strong_tier,
            reason="Model routing disabled; defaulting to strong tier",
            complexity_score=complexity,
            retrieval_top_score=round(top_score, 4),
        )

    if not retrieved_chunks or top_score < cfg.confidence_threshold:
        return RouteDecision(
            route_decision="strong_tier",
            tier_config=cfg.strong_tier,
            reason=(
                f"Low retrieval confidence (top_score={top_score:.2f} < "
                f"{cfg.confidence_threshold:.2f}); escalated to strong tier"
            ),
            complexity_score=complexity,
            retrieval_top_score=round(top_score, 4),
        )

    if complexity >= cfg.complexity_threshold:
        return RouteDecision(
            route_decision="strong_tier",
            tier_config=cfg.strong_tier,
            reason=(
                f"High query complexity (score={complexity:.2f} >= "
                f"{cfg.complexity_threshold:.2f}); escalated to strong tier"
            ),
            complexity_score=complexity,
            retrieval_top_score=round(top_score, 4),
        )

    # Multi-document synthesis check: if top-2 chunks from different docs are both strongly relevant
    # and query asks for connecting ideas ("with", "between", "under")
    if (
        len(retrieved_chunks) >= 2
        and retrieved_chunks[0].document_id != retrieved_chunks[1].document_id
        and second_score >= top_score - 0.04
        and complexity >= cfg.complexity_threshold * 0.72
    ):
        return RouteDecision(
            route_decision="strong_tier",
            tier_config=cfg.strong_tier,
            reason="Cross-document synthesis detected across closely ranked sources; escalated to strong tier",
            complexity_score=complexity,
            retrieval_top_score=round(top_score, 4),
        )

    return RouteDecision(
        route_decision="fast_tier",
        tier_config=cfg.fast_tier,
        reason=(
            f"Low complexity ({complexity:.2f} < {cfg.complexity_threshold:.2f}) and "
            f"high retrieval confidence ({top_score:.2f} >= {cfg.confidence_threshold:.2f})"
        ),
        complexity_score=complexity,
        retrieval_top_score=round(top_score, 4),
    )
