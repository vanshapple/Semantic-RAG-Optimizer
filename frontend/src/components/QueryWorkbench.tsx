import React, { useState } from "react";
import { Play, Sparkles, GitCompare, Database, Clock, DollarSign } from "lucide-react";
import { api } from "../api";
import type { CompareQueryResponse, PipelineMode, QueryResponse } from "../types";

interface Props {
  onActivity: () => void;
}

const SAMPLE_QUERIES = [
  "What is the rate limit for Free tier accounts?",
  "What is the Free tier account rate limit?",
  "Compare the pricing and latency trade-offs between the fast tier and strong tier models.",
  "Explain why the circuit breaker opens and how it recovers from upstream failures.",
  "What encryption standard protects SQLite database backups?",
];

function routeBadgeClass(route: string): string {
  if (route === "cache_hit") return "badge badge-cache";
  if (route === "fast_tier") return "badge badge-fast";
  if (route === "strong_tier") return "badge badge-strong";
  return "badge badge-baseline";
}

function ResultCard({ title, res }: { title: string; res: QueryResponse }) {
  return (
    <div className="card">
      <div className="row-between">
        <h3 className="card-title">{title}</h3>
        <span className={routeBadgeClass(res.route_decision)}>
          {res.route_decision} · {res.model_used}
        </span>
      </div>
      <p className="card-subtitle" style={{ marginBottom: 8 }}>
        {res.route_reason}
      </p>

      {res.cache_hit && res.matched_cache_query && (
        <div className="banner-ok" style={{ marginBottom: 10, padding: "8px 12px", fontSize: "0.8rem" }}>
          Matched cached query: <strong>"{res.matched_cache_query}"</strong> (cosine similarity:{" "}
          <strong>{res.cache_similarity?.toFixed(3)}</strong>)
        </div>
      )}

      <div className="answer-box">{res.answer}</div>

      <div className="meta-grid">
        <div className="meta-item">
          <span>Latency</span>
          <strong>{res.latency_ms.toFixed(1)} ms</strong>
        </div>
        <div className="meta-item">
          <span>Est. Cost</span>
          <strong>${res.estimated_cost_usd.toFixed(6)}</strong>
        </div>
        <div className="meta-item">
          <span>Tokens (In / Out)</span>
          <strong>
            {res.input_tokens} / {res.output_tokens}
          </strong>
        </div>
        <div className="meta-item">
          <span>Complexity Score</span>
          <strong>{res.complexity_score.toFixed(2)}</strong>
        </div>
        <div className="meta-item">
          <span>Top Retrieval Sim</span>
          <strong>{res.retrieval_top_score.toFixed(3)}</strong>
        </div>
        <div className="meta-item">
          <span>Cache Sim</span>
          <strong>{res.cache_similarity !== null ? res.cache_similarity.toFixed(3) : "—"}</strong>
        </div>
      </div>

      <div>
        <div style={{ fontSize: "0.8rem", color: "var(--muted)", fontWeight: 600, marginBottom: 6 }}>
          Citations ({res.citations.length})
        </div>
        <div className="citation-list">
          {res.citations.map((c) => (
            <div className="citation-card" key={`${c.chunk_id}-${c.citation_id}`}>
              <div className="citation-header">
                <span>
                  [{c.citation_id}] {c.document_title} (chunk #{c.chunk_index})
                </span>
                <span>sim {c.similarity.toFixed(3)}</span>
              </div>
              <div style={{ color: "var(--muted)" }}>{c.snippet}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export const QueryWorkbench: React.FC<Props> = ({ onActivity }) => {
  const [query, setQuery] = useState(SAMPLE_QUERIES[0]);
  const [mode, setMode] = useState<"compare" | PipelineMode>("compare");
  const [bypassCache, setBypassCache] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<QueryResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareQueryResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      if (mode === "compare") {
        const res = await api.compareQuery(query.trim(), bypassCache);
        setCompareResult(res);
        setSingleResult(null);
      } else {
        const res = await api.runQuery(query.trim(), mode, bypassCache);
        setSingleResult(res);
        setCompareResult(null);
      }
      onActivity();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="stack-lg">
      <div className="card">
        <h2 className="card-title">
          <Sparkles size={18} color="#38bdf8" /> Interactive RAG Query Workbench
        </h2>
        <p className="card-subtitle">
          Test semantic retrieval, citation-grounded answers, semantic caching, and model routing live.
          Run a query once, then try a paraphrase to observe a zero-cost semantic cache hit.
        </p>

        <form onSubmit={handleSubmit} className="stack-lg" style={{ gap: 12 }}>
          <textarea
            className="textarea"
            rows={3}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask a question across your indexed documents..."
          />

          <div className="row-between">
            <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
              <select
                className="select"
                style={{ width: "auto" }}
                value={mode}
                onChange={(e) => setMode(e.target.value as "compare" | PipelineMode)}
              >
                <option value="compare">Side-by-Side (Baseline vs Optimized)</option>
                <option value="optimized">Optimized Pipeline Only</option>
                <option value="baseline">Baseline Pipeline Only (Always Strong)</option>
              </select>

              <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: "0.84rem", color: "var(--muted)" }}>
                <input
                  type="checkbox"
                  checked={bypassCache}
                  onChange={(e) => setBypassCache(e.target.checked)}
                />
                Bypass semantic cache
              </label>
            </div>

            <button className="btn btn-primary" type="submit" disabled={loading || !query.trim()}>
              <Play size={15} />
              {loading ? "Running Pipeline..." : "Execute Query"}
            </button>
          </div>
        </form>

        <div className="pill-list">
          {SAMPLE_QUERIES.map((sq) => (
            <button
              key={sq}
              type="button"
              className="sample-pill"
              onClick={() => setQuery(sq)}
            >
              {sq}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="banner-err">{error}</div>}

      {compareResult && (
        <div className="stack-lg">
          <div className="grid-3">
            <div className="kpi-card">
              <div className="kpi-label">
                <DollarSign size={13} style={{ verticalAlign: "middle" }} /> Cost Savings
              </div>
              <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                {compareResult.cost_savings_pct.toFixed(1)}%
              </div>
              <div className="kpi-sub">
                Saved ${compareResult.cost_savings_usd.toFixed(6)} on this query
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">
                <Clock size={13} style={{ verticalAlign: "middle" }} /> Latency Reduction
              </div>
              <div className="kpi-value" style={{ color: "var(--accent)" }}>
                {compareResult.latency_delta_ms >= 0 ? "-" : "+"}
                {Math.abs(compareResult.latency_delta_ms).toFixed(1)} ms
              </div>
              <div className="kpi-sub">
                {compareResult.baseline.latency_ms.toFixed(1)} ms → {compareResult.optimized.latency_ms.toFixed(1)} ms
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">
                <GitCompare size={13} style={{ verticalAlign: "middle" }} /> Optimized Decision
              </div>
              <div className="kpi-value" style={{ fontSize: "1.3rem" }}>
                {compareResult.optimized.route_decision}
              </div>
              <div className="kpi-sub">
                <Database size={12} style={{ verticalAlign: "middle" }} /> {compareResult.optimized.model_used}
              </div>
            </div>
          </div>

          <div className="grid-2">
            <ResultCard title="Baseline Pipeline" res={compareResult.baseline} />
            <ResultCard title="Optimized Pipeline" res={compareResult.optimized} />
          </div>
        </div>
      )}

      {singleResult && (
        <ResultCard
          title={
            singleResult.pipeline_mode === "baseline"
              ? "Baseline Pipeline Result"
              : "Optimized Pipeline Result"
          }
          res={singleResult}
        />
      )}
    </div>
  );
};
