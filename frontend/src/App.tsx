import React, { useCallback, useEffect, useState } from "react";
import { BarChart3, Cpu, Database, MessageSquareCode, Sliders } from "lucide-react";
import { api } from "./api";
import { BenchmarkAnalytics } from "./components/BenchmarkAnalytics";
import { CorpusManager } from "./components/CorpusManager";
import { QueryWorkbench } from "./components/QueryWorkbench";
import { RouterConfigPanel } from "./components/RouterConfigPanel";
import type { AnalyticsOverview, HealthResponse } from "./types";

type TabId = "workbench" | "analytics" | "corpus" | "config";

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("analytics");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsOverview | null>(null);

  const refreshState = useCallback(async () => {
    try {
      const [h, a] = await Promise.all([api.getHealth(), api.getAnalytics()]);
      setHealth(h);
      setAnalytics(a);
    } catch {
      // Backend may still be starting up
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon">
              <Cpu size={20} />
            </div>
            <div>
              <h1>Semantic RAG Optimizer</h1>
              <p>Sentence Transformers · SQLite Semantic Cache · Configurable Model Router</p>
            </div>
          </div>

          <nav className="nav-tabs">
            <button
              className={`nav-tab ${activeTab === "workbench" ? "active" : ""}`}
              onClick={() => setActiveTab("workbench")}
            >
              <MessageSquareCode size={15} /> Query Workbench
            </button>
            <button
              className={`nav-tab ${activeTab === "analytics" ? "active" : ""}`}
              onClick={() => setActiveTab("analytics")}
            >
              <BarChart3 size={15} /> Benchmark & Analytics
            </button>
            <button
              className={`nav-tab ${activeTab === "corpus" ? "active" : ""}`}
              onClick={() => setActiveTab("corpus")}
            >
              <Database size={15} /> Knowledge Base & Cache
            </button>
            <button
              className={`nav-tab ${activeTab === "config" ? "active" : ""}`}
              onClick={() => setActiveTab("config")}
            >
              <Sliders size={15} /> Router & Policy
            </button>
          </nav>

          <div className="health-pill">
            <span className="dot" />
            {health ? (
              <span>
                {health.documents} docs · {health.chunks} chunks · v{health.corpus_version} ·{" "}
                {health.embedding_model}
              </span>
            ) : (
              <span>Connecting to FastAPI...</span>
            )}
          </div>
        </div>
      </header>

      <main className="main-container">
        {activeTab === "workbench" && <QueryWorkbench onActivity={refreshState} />}
        {activeTab === "analytics" && (
          <BenchmarkAnalytics analytics={analytics} onRefresh={refreshState} />
        )}
        {activeTab === "corpus" && <CorpusManager onCorpusChange={refreshState} />}
        {activeTab === "config" && <RouterConfigPanel onConfigSaved={refreshState} />}
      </main>
    </div>
  );
}

export default App;
