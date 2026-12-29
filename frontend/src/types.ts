export type PipelineMode = "baseline" | "optimized";
export type RouteDecision = "cache_hit" | "fast_tier" | "strong_tier" | "baseline_strong";

export interface Citation {
  citation_id: number;
  document_id: number;
  document_title: string;
  chunk_id: number;
  chunk_index: number;
  similarity: number;
  snippet: string;
}

export interface QueryResponse {
  query: string;
  pipeline_mode: PipelineMode;
  answer: string;
  citations: Citation[];
  route_decision: RouteDecision;
  route_reason: string;
  model_used: string;
  cache_hit: boolean;
  cache_similarity: number | null;
  matched_cache_query: string | null;
  retrieval_top_score: number;
  complexity_score: number;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: number;
  created_at: string;
}

export interface CompareQueryResponse {
  baseline: QueryResponse;
  optimized: QueryResponse;
  cost_savings_usd: number;
  cost_savings_pct: number;
  latency_delta_ms: number;
}

export interface DocumentSummary {
  id: number;
  title: string;
  source_type: string;
  chunk_count: number;
  char_count: number;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface CacheEntrySummary {
  id: number;
  query_text: string;
  model_tier: string;
  model_name: string;
  retrieval_top_score: number;
  hit_count: number;
  corpus_version: number;
  created_at: string;
}

export interface ModelTierConfig {
  tier: "fast" | "strong";
  model_name: string;
  input_cost_per_1m: number;
  output_cost_per_1m: number;
  base_latency_ms: number;
  tokens_per_second: number;
}

export interface OptimizerConfig {
  embedding_model: string;
  chunk_size: number;
  chunk_overlap: number;
  top_k: number;
  cache_enabled: boolean;
  cache_similarity_threshold: number;
  cache_ttl_seconds: number;
  routing_enabled: boolean;
  complexity_threshold: number;
  confidence_threshold: number;
  fast_tier: ModelTierConfig;
  strong_tier: ModelTierConfig;
  llm_provider: "demo" | "openai_compatible";
  openai_base_url: string;
  openai_api_key: string;
}

export interface LatencyPercentiles {
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
}

export interface BenchmarkSummary {
  total_questions: number;
  baseline_total_cost_usd: number;
  optimized_total_cost_usd: number;
  cost_reduction_pct: number;
  cache_hits: number;
  cache_hit_rate_pct: number;
  cache_correct_hits: number;
  cache_false_positives: number;
  cache_precision_pct: number;
  fast_tier_count: number;
  strong_tier_count: number;
  baseline_avg_quality: number;
  optimized_avg_quality: number;
  quality_retention_pct: number;
  baseline_latency: LatencyPercentiles;
  optimized_latency: LatencyPercentiles;
  latency_by_route: Record<string, LatencyPercentiles>;
}

export interface BenchmarkQuestionResult {
  question_id: number;
  category: string;
  question_text: string;
  expected_answer: string;
  expected_doc_title: string;
  is_cache_probe: boolean;
  cache_probe_of: number | null;
  baseline_answer: string;
  baseline_model: string;
  baseline_latency_ms: number;
  baseline_cost_usd: number;
  baseline_quality: number;
  optimized_answer: string;
  optimized_route: string;
  optimized_route_reason: string;
  optimized_model: string;
  optimized_cache_hit: boolean;
  optimized_cache_similarity: number | null;
  optimized_matched_query: string | null;
  optimized_cache_correct: boolean | null;
  optimized_latency_ms: number;
  optimized_cost_usd: number;
  optimized_quality: number;
}

export interface BenchmarkRunResponse {
  id: number;
  name: string;
  created_at: string;
  total_questions: number;
  summary: BenchmarkSummary;
  results: BenchmarkQuestionResult[];
}

export interface HealthResponse {
  status: string;
  embedding_model: string;
  llm_provider: string;
  corpus_version: number;
  documents: number;
  chunks: number;
  embedder_ready: boolean;
}

export interface AnalyticsOverview {
  corpus: {
    documents: number;
    chunks: number;
    corpus_version: number;
  };
  cache: {
    active_entries: number;
    total_hits: number;
    similarity_threshold: number;
    enabled: boolean;
  };
  live_queries: {
    total_logged: number;
    route_counts: Record<string, number>;
    latency_by_mode: Record<string, LatencyPercentiles>;
    latency_by_route: Record<string, LatencyPercentiles>;
    cost_by_mode_usd: Record<string, number>;
    scatter_points: Array<{
      id: number;
      query_text: string;
      pipeline_mode: string;
      route_decision: string;
      complexity_score: number;
      retrieval_top_score: number;
      latency_ms: number;
      estimated_cost_usd: number;
      cache_hit: boolean;
    }>;
  };
  latest_benchmark: (BenchmarkSummary & {
    run_id: number;
    run_name: string;
    created_at: string;
  }) | null;
  category_quality: Array<{
    category: string;
    count: number;
    baseline_quality: number;
    optimized_quality: number;
    baseline_avg_cost: number;
    optimized_avg_cost: number;
  }>;
  routing_breakdown_benchmark: Array<{
    route: string;
    count: number;
    percentage: number;
  }>;
  cache_probe_details: Array<{
    question_id: number;
    question_text: string;
    is_cache_probe: boolean;
    cache_hit: boolean;
    similarity: number | null;
    matched_query: string | null;
    cache_correct: boolean | null;
    route: string;
  }>;
}
