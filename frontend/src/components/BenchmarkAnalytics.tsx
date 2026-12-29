import React, { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
  PieChart,
  Pie,
  Cell,
} from "recharts";
import { Activity, CheckCircle2, Play, ShieldAlert } from "lucide-react";
import { api } from "../api";
import type { AnalyticsOverview, BenchmarkRunResponse } from "../types";

interface Props {
  analytics: AnalyticsOverview | null;
  onRefresh: () => void;
}

const ROUTE_COLORS: Record<string, string> = {
  cache_hit: "#10b981",
  fast_tier: "#38bdf8",
  strong_tier: "#a78bfa",
};

export const BenchmarkAnalytics: React.FC<Props> = ({ analytics, onRefresh }) => {
  const [runs, setRuns] = useState<BenchmarkRunResponse[]>([]);
  const [selectedRun, setSelectedRun] = useState<BenchmarkRunResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [routeFilter, setRouteFilter] = useState<string>("all");
  const [searchTerm, setSearchTerm] = useState("");
  const [error, setError] = useState<string | null>(null);

  const loadRuns = async () => {
    try {
      const list = await api.listBenchmarks();
      setRuns(list);
      if (list.length > 0) {
        const full = await api.getBenchmark(list[0].id);
        setSelectedRun(full);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    void loadRuns();
  }, []);

  const handleRunBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      const created = await api.runBenchmark(
        `50-Question Suite (${new Date().toLocaleTimeString()})`,
        true
      );
      setSelectedRun(created);
      const list = await api.listBenchmarks();
      setRuns(list);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const handleSelectRun = async (runId: number) => {
    try {
      const full = await api.getBenchmark(runId);
      setSelectedRun(full);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const summary = selectedRun?.summary ?? analytics?.latest_benchmark ?? null;

  const latencyComparisonData = summary
    ? [
        {
          metric: "p50 Latency (ms)",
          Baseline: summary.baseline_latency.p50_ms,
          Optimized: summary.optimized_latency.p50_ms,
        },
        {
          metric: "p95 Latency (ms)",
          Baseline: summary.baseline_latency.p95_ms,
          Optimized: summary.optimized_latency.p95_ms,
        },
        {
          metric: "Mean Latency (ms)",
          Baseline: summary.baseline_latency.mean_ms,
          Optimized: summary.optimized_latency.mean_ms,
        },
      ]
    : [];

  const routePieData = summary
    ? [
        { name: "cache_hit", value: summary.cache_hits },
        { name: "fast_tier", value: summary.fast_tier_count },
        { name: "strong_tier", value: summary.strong_tier_count },
      ]
    : [];

  const routeLatencyData = summary
    ? Object.entries(summary.latency_by_route).map(([route, stats]) => ({
        route,
        p50: stats.p50_ms,
        p95: stats.p95_ms,
      }))
    : [];

  const qualityChartData = analytics?.category_quality ?? [];

  const filteredResults = (selectedRun?.results ?? []).filter((r) => {
    const matchesRoute = routeFilter === "all" || r.optimized_route === routeFilter;
    const matchesSearch =
      !searchTerm.trim() ||
      r.question_text.toLowerCase().includes(searchTerm.toLowerCase()) ||
      r.expected_doc_title.toLowerCase().includes(searchTerm.toLowerCase());
    return matchesRoute && matchesSearch;
  });

  const cacheHitRows = (selectedRun?.results ?? []).filter(
    (r) => r.optimized_cache_hit || r.is_cache_probe
  );

  return (
    <div className="stack-lg">
      <div className="card">
        <div className="row-between">
          <div>
            <h2 className="card-title">
              <Activity size={18} color="#38bdf8" /> 50-Question Benchmark & Optimization Analytics
            </h2>
            <p className="card-subtitle" style={{ marginBottom: 0 }}>
              Compares Baseline (no cache, always strong tier) vs Optimized (semantic cache + complexity-confidence router).
            </p>
          </div>
          <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            {runs.length > 0 && (
              <select
                className="select"
                style={{ width: "auto" }}
                value={selectedRun?.id ?? runs[0].id}
                onChange={(e) => void handleSelectRun(Number(e.target.value))}
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    #{r.id} · {r.name} ({r.summary.cost_reduction_pct.toFixed(1)}% saved)
                  </option>
                ))}
              </select>
            )}
            <button className="btn btn-primary" onClick={handleRunBenchmark} disabled={running}>
              <Play size={15} />
              {running ? "Running 50 Questions..." : "Run 50-Question Benchmark"}
            </button>
          </div>
        </div>
      </div>

      {error && <div className="banner-err">{error}</div>}

      {!summary ? (
        <div className="card" style={{ textAlign: "center", padding: "42px 20px" }}>
          <h3 style={{ marginTop: 0 }}>No Benchmark Run Recorded Yet</h3>
          <p style={{ color: "var(--muted)", maxWidth: 520, margin: "8px auto 18px" }}>
            Click <strong>Run 50-Question Benchmark</strong> above to evaluate baseline vs optimized pipelines
            across cost, cache hit rate, cache correctness, answer quality, and p50/p95 latency.
          </p>
          <button className="btn btn-primary" onClick={handleRunBenchmark} disabled={running}>
            <Play size={15} />
            {running ? "Running 50 Questions..." : "Run Demo 50-Question Benchmark"}
          </button>
        </div>
      ) : (
        <>
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">Estimated Cost Reduction</div>
              <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                {summary.cost_reduction_pct.toFixed(1)}%
              </div>
              <div className="kpi-sub">
                ${summary.baseline_total_cost_usd.toFixed(5)} → ${summary.optimized_total_cost_usd.toFixed(5)}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">Semantic Cache Hit Rate</div>
              <div className="kpi-value" style={{ color: "var(--accent)" }}>
                {summary.cache_hit_rate_pct.toFixed(1)}%
              </div>
              <div className="kpi-sub">
                {summary.cache_hits}/{summary.total_questions} hits · Precision {summary.cache_precision_pct.toFixed(1)}%
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">Quality Retention</div>
              <div className="kpi-value" style={{ color: "var(--violet)" }}>
                {summary.quality_retention_pct.toFixed(1)}%
              </div>
              <div className="kpi-sub">
                Baseline {summary.baseline_avg_quality.toFixed(3)} vs Opt {summary.optimized_avg_quality.toFixed(3)}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">p50 / p95 Latency</div>
              <div className="kpi-value" style={{ fontSize: "1.32rem" }}>
                {summary.optimized_latency.p50_ms.toFixed(0)} / {summary.optimized_latency.p95_ms.toFixed(0)} ms
              </div>
              <div className="kpi-sub">
                Baseline: {summary.baseline_latency.p50_ms.toFixed(0)} / {summary.baseline_latency.p95_ms.toFixed(0)} ms
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Latency Trade-off: Baseline vs Optimized</h3>
              <p className="card-subtitle">Median (p50), tail (p95), and mean end-to-end latency in ms</p>
              <div style={{ width: "100%", height: 260 }}>
                <ResponsiveContainer>
                  <BarChart data={latencyComparisonData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#24314a" />
                    <XAxis dataKey="metric" stroke="#93a4bf" fontSize={12} />
                    <YAxis stroke="#93a4bf" fontSize={12} />
                    <Tooltip
                      contentStyle={{ background: "#121927", border: "1px solid #24314a", borderRadius: 8 }}
                    />
                    <Legend />
                    <Bar dataKey="Baseline" fill="#64748b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Optimized" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">Routing Decisions Distribution</h3>
              <p className="card-subtitle">
                Share of 50 queries served by cache, fast tier, and strong tier
              </p>
              <div style={{ width: "100%", height: 260 }}>
                <ResponsiveContainer>
                  <PieChart>
                    <Pie
                      data={routePieData}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={55}
                      outerRadius={92}
                      label={({ name, value }) => `${name}: ${value}`}
                    >
                      {routePieData.map((entry) => (
                        <Cell key={entry.name} fill={ROUTE_COLORS[entry.name] || "#38bdf8"} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{ background: "#121927", border: "1px solid #24314a", borderRadius: 8 }}
                    />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h3 className="card-title">Answer-Quality Comparison by Category</h3>
              <p className="card-subtitle">
                Reference similarity, key-term recall, and citation groundedness (0.0 – 1.0)
              </p>
              <div style={{ width: "100%", height: 240 }}>
                <ResponsiveContainer>
                  <BarChart data={qualityChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#24314a" />
                    <XAxis dataKey="category" stroke="#93a4bf" fontSize={12} />
                    <YAxis domain={[0, 1]} stroke="#93a4bf" fontSize={12} />
                    <Tooltip
                      contentStyle={{ background: "#121927", border: "1px solid #24314a", borderRadius: 8 }}
                    />
                    <Legend />
                    <Bar dataKey="baseline_quality" name="Baseline Quality" fill="#64748b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="optimized_quality" name="Optimized Quality" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">p50 & p95 Latency by Route Path</h3>
              <p className="card-subtitle">
                Latency profile segmented by cache_hit, fast_tier, and strong_tier
              </p>
              <div style={{ width: "100%", height: 240 }}>
                <ResponsiveContainer>
                  <BarChart data={routeLatencyData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#24314a" />
                    <XAxis dataKey="route" stroke="#93a4bf" fontSize={12} />
                    <YAxis stroke="#93a4bf" fontSize={12} />
                    <Tooltip
                      contentStyle={{ background: "#121927", border: "1px solid #24314a", borderRadius: 8 }}
                    />
                    <Legend />
                    <Bar dataKey="p50" name="p50 (ms)" fill="#10b981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="p95" name="p95 (ms)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {cacheHitRows.length > 0 && (
            <div className="card">
              <h3 className="card-title">Cache Correctness & Semantic Probe Inspection</h3>
              <p className="card-subtitle">
                Verifies whether semantic cache hits matched the intended original query without false-positive collisions
              </p>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Q#</th>
                      <th>Incoming Question</th>
                      <th>Matched Cached Query</th>
                      <th>Cosine Sim</th>
                      <th>Route</th>
                      <th>Correctness</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cacheHitRows.map((row) => (
                      <tr key={row.question_id}>
                        <td>#{row.question_id}</td>
                        <td>{row.question_text}</td>
                        <td style={{ color: "var(--muted)" }}>
                          {row.optimized_matched_query ?? "—"}
                        </td>
                        <td>
                          {row.optimized_cache_similarity !== null
                            ? row.optimized_cache_similarity.toFixed(3)
                            : "—"}
                        </td>
                        <td>
                          <span className="badge badge-cache">{row.optimized_route}</span>
                        </td>
                        <td>
                          {row.optimized_cache_correct === true ? (
                            <span className="badge badge-cache">
                              <CheckCircle2 size={12} /> True Positive
                            </span>
                          ) : row.optimized_cache_correct === false ? (
                            <span className="badge badge-err">
                              <ShieldAlert size={12} /> False Positive
                            </span>
                          ) : (
                            <span className="badge badge-warn">Missed Cache</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {selectedRun && selectedRun.results.length > 0 && (
            <div className="card">
              <div className="row-between" style={{ marginBottom: 12 }}>
                <div>
                  <h3 className="card-title">Per-Question Benchmark Trace (50 Questions)</h3>
                  <p className="card-subtitle" style={{ marginBottom: 0 }}>
                    Inspect routing decisions, cost deltas, quality scores, and latency per question
                  </p>
                </div>
                <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                  <input
                    className="input"
                    style={{ width: 220 }}
                    placeholder="Filter questions or docs..."
                    value={searchTerm}
                    onChange={(e) => setSearchTerm(e.target.value)}
                  />
                  <select
                    className="select"
                    style={{ width: "auto" }}
                    value={routeFilter}
                    onChange={(e) => setRouteFilter(e.target.value)}
                  >
                    <option value="all">All Routes ({selectedRun.results.length})</option>
                    <option value="cache_hit">cache_hit</option>
                    <option value="fast_tier">fast_tier</option>
                    <option value="strong_tier">strong_tier</option>
                  </select>
                </div>
              </div>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Category</th>
                      <th>Question</th>
                      <th>Opt Route</th>
                      <th>Model</th>
                      <th>Base → Opt Cost</th>
                      <th>Base → Opt Latency</th>
                      <th>Quality (B / O)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredResults.map((r) => (
                      <tr key={r.question_id}>
                        <td>{r.question_id}</td>
                        <td>
                          <span className="badge badge-baseline">{r.category}</span>
                        </td>
                        <td>
                          <div>{r.question_text}</div>
                          <div style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: 2 }}>
                            {r.optimized_route_reason}
                          </div>
                        </td>
                        <td>
                          <span
                            className={`badge ${
                              r.optimized_route === "cache_hit"
                                ? "badge-cache"
                                : r.optimized_route === "fast_tier"
                                ? "badge-fast"
                                : "badge-strong"
                            }`}
                          >
                            {r.optimized_route}
                          </span>
                        </td>
                        <td>{r.optimized_model}</td>
                        <td>
                          ${r.baseline_cost_usd.toFixed(5)} →{" "}
                          <strong style={{ color: "var(--emerald)" }}>
                            ${r.optimized_cost_usd.toFixed(5)}
                          </strong>
                        </td>
                        <td>
                          {r.baseline_latency_ms.toFixed(0)} →{" "}
                          <strong>{r.optimized_latency_ms.toFixed(0)} ms</strong>
                        </td>
                        <td>
                          {r.baseline_quality.toFixed(2)} /{" "}
                          <strong>{r.optimized_quality.toFixed(2)}</strong>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
