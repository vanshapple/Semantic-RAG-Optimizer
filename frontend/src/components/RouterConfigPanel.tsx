import React, { useEffect, useState } from "react";
import { Save, Sliders } from "lucide-react";
import { api } from "../api";
import type { OptimizerConfig } from "../types";

interface Props {
  onConfigSaved: () => void;
}

export const RouterConfigPanel: React.FC<Props> = ({ onConfigSaved }) => {
  const [cfg, setCfg] = useState<OptimizerConfig | null>(null);
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .getConfig()
      .then(setCfg)
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  if (!cfg) {
    return <div className="card">Loading configuration...</div>;
  }

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setStatus(null);
    setError(null);
    try {
      const saved = await api.updateConfig(cfg);
      setCfg(saved);
      setStatus("Optimizer routing & cache policy updated.");
      onConfigSaved();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={handleSave} className="stack-lg">
      {status && <div className="banner-ok">{status}</div>}
      {error && <div className="banner-err">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <h2 className="card-title">
            <Sliders size={18} color="#38bdf8" /> Semantic Cache & Retrieval Policy
          </h2>
          <p className="card-subtitle">
            Tune the cosine similarity threshold to balance cache hit rate against semantic collision risk.
          </p>

          <div className="stack-lg" style={{ gap: 14 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <input
                type="checkbox"
                checked={cfg.cache_enabled}
                onChange={(e) => setCfg({ ...cfg, cache_enabled: e.target.checked })}
              />
              Enable Semantic Cache
            </label>

            <div>
              <div className="row-between" style={{ fontSize: "0.85rem" }}>
                <span>Cache Similarity Threshold</span>
                <strong>{cfg.cache_similarity_threshold.toFixed(2)}</strong>
              </div>
              <input
                type="range"
                min={0.65}
                max={0.98}
                step={0.01}
                style={{ width: "100%" }}
                value={cfg.cache_similarity_threshold}
                onChange={(e) =>
                  setCfg({ ...cfg, cache_similarity_threshold: Number(e.target.value) })
                }
              />
              <div style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                Lower increases hit rate but risks semantic collisions; 0.87–0.90 is optimal.
              </div>
            </div>

            <div className="grid-2">
              <div>
                <label style={{ fontSize: "0.8rem", color: "var(--muted)" }}>Top-K Chunks</label>
                <input
                  type="number"
                  min={1}
                  max={12}
                  className="input"
                  value={cfg.top_k}
                  onChange={(e) => setCfg({ ...cfg, top_k: Number(e.target.value) })}
                />
              </div>
              <div>
                <label style={{ fontSize: "0.8rem", color: "var(--muted)" }}>Cache TTL (seconds)</label>
                <input
                  type="number"
                  min={60}
                  className="input"
                  value={cfg.cache_ttl_seconds}
                  onChange={(e) => setCfg({ ...cfg, cache_ttl_seconds: Number(e.target.value) })}
                />
              </div>
            </div>
          </div>
        </div>

        <div className="card">
          <h2 className="card-title">Configurable Model Router</h2>
          <p className="card-subtitle">
            Escalate complex or low-confidence queries to the strong tier while dispatching simple lookups to the fast tier.
          </p>

          <div className="stack-lg" style={{ gap: 14 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <input
                type="checkbox"
                checked={cfg.routing_enabled}
                onChange={(e) => setCfg({ ...cfg, routing_enabled: e.target.checked })}
              />
              Enable Complexity + Confidence Routing
            </label>

            <div>
              <div className="row-between" style={{ fontSize: "0.85rem" }}>
                <span>Complexity Escalation Threshold</span>
                <strong>{cfg.complexity_threshold.toFixed(2)}</strong>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.95}
                step={0.01}
                style={{ width: "100%" }}
                value={cfg.complexity_threshold}
                onChange={(e) =>
                  setCfg({ ...cfg, complexity_threshold: Number(e.target.value) })
                }
              />
            </div>

            <div>
              <div className="row-between" style={{ fontSize: "0.85rem" }}>
                <span>Min Retrieval Confidence (Top-1 Sim)</span>
                <strong>{cfg.confidence_threshold.toFixed(2)}</strong>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.85}
                step={0.01}
                style={{ width: "100%" }}
                value={cfg.confidence_threshold}
                onChange={(e) =>
                  setCfg({ ...cfg, confidence_threshold: Number(e.target.value) })
                }
              />
            </div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title">Fast Tier Pricing & Model</h3>
          <div className="grid-3" style={{ marginTop: 10 }}>
            <div>
              <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Model Name</label>
              <input
                className="input"
                value={cfg.fast_tier.model_name}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    fast_tier: { ...cfg.fast_tier, model_name: e.target.value },
                  })
                }
              />
            </div>
            <div>
              <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Input $/1M</label>
              <input
                type="number"
                step="0.01"
                className="input"
                value={cfg.fast_tier.input_cost_per_1m}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    fast_tier: { ...cfg.fast_tier, input_cost_per_1m: Number(e.target.value) },
                  })
                }
              />
            </div>
            <div>
              <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Output $/1M</label>
              <input
                type="number"
                step="0.01"
                className="input"
                value={cfg.fast_tier.output_cost_per_1m}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    fast_tier: { ...cfg.fast_tier, output_cost_per_1m: Number(e.target.value) },
                  })
                }
              />
            </div>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Strong Tier Pricing & Model</h3>
          <div className="grid-3" style={{ marginTop: 10 }}>
            <div>
              <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Model Name</label>
              <input
                className="input"
                value={cfg.strong_tier.model_name}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    strong_tier: { ...cfg.strong_tier, model_name: e.target.value },
                  })
                }
              />
            </div>
            <div>
              <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Input $/1M</label>
              <input
                type="number"
                step="0.01"
                className="input"
                value={cfg.strong_tier.input_cost_per_1m}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    strong_tier: { ...cfg.strong_tier, input_cost_per_1m: Number(e.target.value) },
                  })
                }
              />
            </div>
            <div>
              <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Output $/1M</label>
              <input
                type="number"
                step="0.01"
                className="input"
                value={cfg.strong_tier.output_cost_per_1m}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    strong_tier: { ...cfg.strong_tier, output_cost_per_1m: Number(e.target.value) },
                  })
                }
              />
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="row-between">
          <div>
            <h3 className="card-title">LLM Generation Provider</h3>
            <p className="card-subtitle" style={{ marginBottom: 0 }}>
              Runs grounded extractive citation synthesis in Demo Mode out of the box, or connects to any OpenAI-compatible API.
            </p>
          </div>
          <button type="submit" className="btn btn-primary" disabled={saving}>
            <Save size={15} />
            {saving ? "Saving..." : "Save Policy"}
          </button>
        </div>

        <div className="grid-3" style={{ marginTop: 14 }}>
          <div>
            <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Provider Mode</label>
            <select
              className="select"
              value={cfg.llm_provider}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  llm_provider: e.target.value as "demo" | "openai_compatible",
                })
              }
            >
              <option value="demo">Demo Grounded Generator (No API Key Needed)</option>
              <option value="openai_compatible">Live OpenAI-Compatible Endpoint</option>
            </select>
          </div>
          <div>
            <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Base URL</label>
            <input
              className="input"
              value={cfg.openai_base_url}
              onChange={(e) => setCfg({ ...cfg, openai_base_url: e.target.value })}
            />
          </div>
          <div>
            <label style={{ fontSize: "0.78rem", color: "var(--muted)" }}>API Key (optional)</label>
            <input
              type="password"
              className="input"
              placeholder="sk-..."
              value={cfg.openai_api_key}
              onChange={(e) => setCfg({ ...cfg, openai_api_key: e.target.value })}
            />
          </div>
        </div>
      </div>
    </form>
  );
};
