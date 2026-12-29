from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class Citation(BaseModel):
    citation_id: int
    document_id: int
    document_title: str
    chunk_id: int
    chunk_index: int
    similarity: float
    snippet: str


class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=20)
    source_type: str = Field(default="text")
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    id: int
    title: str
    source_type: str
    chunk_count: int
    char_count: int
    metadata: dict[str, Any]
    created_at: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    pipeline_mode: Literal["baseline", "optimized"] = "optimized"
    top_k: int | None = Field(default=None, ge=1, le=12)
    bypass_cache: bool = False


class QueryResponse(BaseModel):
    query: str
    pipeline_mode: Literal["baseline", "optimized"]
    answer: str
    citations: list[Citation]
    route_decision: Literal["cache_hit", "fast_tier", "strong_tier", "baseline_strong"]
    route_reason: str
    model_used: str
    cache_hit: bool
    cache_similarity: float | None = None
    matched_cache_query: str | None = None
    retrieval_top_score: float
    complexity_score: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    created_at: str


class CacheEntrySummary(BaseModel):
    id: int
    query_text: str
    model_tier: str
    model_name: str
    retrieval_top_score: float
    hit_count: int
    corpus_version: int
    created_at: str


class BenchmarkRunRequest(BaseModel):
    name: str = Field(default="Demo 50-Question Benchmark")
    clear_cache_before_run: bool = Field(default=True)


class LatencyPercentiles(BaseModel):
    p50_ms: float
    p95_ms: float
    mean_ms: float


class BenchmarkSummary(BaseModel):
    total_questions: int
    baseline_total_cost_usd: float
    optimized_total_cost_usd: float
    cost_reduction_pct: float
    cache_hits: int
    cache_hit_rate_pct: float
    cache_correct_hits: int
    cache_false_positives: int
    cache_precision_pct: float
    fast_tier_count: int
    strong_tier_count: int
    baseline_avg_quality: float
    optimized_avg_quality: float
    quality_retention_pct: float
    baseline_latency: LatencyPercentiles
    optimized_latency: LatencyPercentiles
    latency_by_route: dict[str, LatencyPercentiles]


class BenchmarkQuestionResult(BaseModel):
    question_id: int
    category: str
    question_text: str
    expected_answer: str
    expected_doc_title: str
    is_cache_probe: bool
    cache_probe_of: int | None
    baseline_answer: str
    baseline_model: str
    baseline_latency_ms: float
    baseline_cost_usd: float
    baseline_quality: float
    optimized_answer: str
    optimized_route: str
    optimized_route_reason: str
    optimized_model: str
    optimized_cache_hit: bool
    optimized_cache_similarity: float | None
    optimized_matched_query: str | None
    optimized_cache_correct: bool | None
    optimized_latency_ms: float
    optimized_cost_usd: float
    optimized_quality: float


class BenchmarkRunResponse(BaseModel):
    id: int
    name: str
    created_at: str
    total_questions: int
    summary: BenchmarkSummary
    results: list[BenchmarkQuestionResult] = Field(default_factory=list)
