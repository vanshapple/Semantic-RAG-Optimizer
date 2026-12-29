import type {
  AnalyticsOverview,
  BenchmarkRunResponse,
  CacheEntrySummary,
  CompareQueryResponse,
  DocumentSummary,
  HealthResponse,
  OptimizerConfig,
  PipelineMode,
  QueryResponse,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers ?? {}),
    },
    ...options,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  getConfig: () => requestJson<OptimizerConfig>("/api/config"),
  updateConfig: (cfg: OptimizerConfig) =>
    requestJson<OptimizerConfig>("/api/config", {
      method: "PUT",
      body: JSON.stringify(cfg),
    }),
  listDocuments: () => requestJson<DocumentSummary[]>("/api/documents"),
  createDocument: (payload: {
    title: string;
    content: string;
    source_type: string;
  }) =>
    requestJson<DocumentSummary>("/api/documents", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadDocument: async (file: File, title?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (title) form.append("title", title);
    const res = await fetch("/api/documents/upload", {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      throw new Error(await res.text());
    }
    return (await res.json()) as DocumentSummary;
  },
  deleteDocument: (id: number) =>
    requestJson<{ deleted: boolean }>(`/api/documents/${id}`, {
      method: "DELETE",
    }),
  runQuery: (query: string, pipeline_mode: PipelineMode, bypass_cache = false) =>
    requestJson<QueryResponse>("/api/query", {
      method: "POST",
      body: JSON.stringify({ query, pipeline_mode, bypass_cache }),
    }),
  compareQuery: (query: string, bypass_cache = false) =>
    requestJson<CompareQueryResponse>("/api/query/compare", {
      method: "POST",
      body: JSON.stringify({ query, pipeline_mode: "optimized", bypass_cache }),
    }),
  listCache: () => requestJson<CacheEntrySummary[]>("/api/cache"),
  clearCache: () =>
    requestJson<{ cleared: number }>("/api/cache", { method: "DELETE" }),
  listBenchmarks: () => requestJson<BenchmarkRunResponse[]>("/api/benchmarks"),
  runBenchmark: (name: string, clear_cache_before_run = true) =>
    requestJson<BenchmarkRunResponse>("/api/benchmarks/run", {
      method: "POST",
      body: JSON.stringify({ name, clear_cache_before_run }),
    }),
  getBenchmark: (runId: number) =>
    requestJson<BenchmarkRunResponse>(`/api/benchmarks/${runId}`),
  getAnalytics: () => requestJson<AnalyticsOverview>("/api/analytics"),
};
