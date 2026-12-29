import React, { useEffect, useState } from "react";
import { Database, FilePlus2, Trash2, Upload, Eraser } from "lucide-react";
import { api } from "../api";
import type { CacheEntrySummary, DocumentSummary } from "../types";

interface Props {
  onCorpusChange: () => void;
}

export const CorpusManager: React.FC<Props> = ({ onCorpusChange }) => {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [cacheEntries, setCacheEntries] = useState<CacheEntrySummary[]>([]);
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const [d, c] = await Promise.all([api.listDocuments(), api.listCache()]);
      setDocs(d);
      setCacheEntries(c);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    void loadAll();
  }, []);

  const handleIngestText = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim()) return;
    setSubmitting(true);
    setError(null);
    setMessage(null);
    try {
      const created = await api.createDocument({
        title: title.trim(),
        content: content.trim(),
        source_type: "text",
      });
      setTitle("");
      setContent("");
      setMessage(`Ingested "${created.title}" into ${created.chunk_count} vector chunks.`);
      await loadAll();
      onCorpusChange();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setSubmitting(true);
    setError(null);
    setMessage(null);
    try {
      const created = await api.uploadDocument(file);
      setMessage(`Uploaded "${created.title}" (${created.chunk_count} chunks indexed).`);
      await loadAll();
      onCorpusChange();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
      e.target.value = "";
    }
  };

  const handleDeleteDoc = async (id: number, docTitle: string) => {
    setError(null);
    setMessage(null);
    try {
      await api.deleteDocument(id);
      setMessage(`Deleted "${docTitle}" and incremented corpus version (stale cache invalidated).`);
      await loadAll();
      onCorpusChange();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleClearCache = async () => {
    setError(null);
    setMessage(null);
    try {
      const res = await api.clearCache();
      setMessage(`Cleared ${res.cleared} semantic cache entries.`);
      await loadAll();
      onCorpusChange();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="stack-lg">
      {message && <div className="banner-ok">{message}</div>}
      {error && <div className="banner-err">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <h2 className="card-title">
            <FilePlus2 size={18} color="#38bdf8" /> Ingest Document
          </h2>
          <p className="card-subtitle">
            Chunk, embed with Sentence Transformers, and index into SQLite. Ingesting bumps corpus_version automatically.
          </p>

          <form onSubmit={handleIngestText} className="stack-lg" style={{ gap: 12 }}>
            <div>
              <label style={{ fontSize: "0.8rem", color: "var(--muted)" }}>Document Title</label>
              <input
                className="input"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="e.g., Kubernetes Autoscaling Runbook"
              />
            </div>
            <div>
              <label style={{ fontSize: "0.8rem", color: "var(--muted)" }}>Document Content</label>
              <textarea
                className="textarea"
                rows={5}
                value={content}
                onChange={(e) => setContent(e.target.value)}
                placeholder="Paste technical documentation, policies, or notes (min 20 chars)..."
              />
            </div>
            <div className="row-between">
              <label className="btn" style={{ cursor: "pointer" }}>
                <Upload size={15} />
                Upload .txt / .md / .pdf / .json
                <input
                  type="file"
                  accept=".txt,.md,.markdown,.pdf,.json"
                  onChange={handleFileUpload}
                  style={{ display: "none" }}
                />
              </label>

              <button
                type="submit"
                className="btn btn-primary"
                disabled={submitting || !title.trim() || content.trim().length < 20}
              >
                <FilePlus2 size={15} />
                {submitting ? "Indexing..." : "Ingest & Embed"}
              </button>
            </div>
          </form>
        </div>

        <div className="card">
          <div className="row-between" style={{ marginBottom: 12 }}>
            <div>
              <h2 className="card-title">
                <Database size={18} color="#10b981" /> Semantic Cache Entries ({cacheEntries.length})
              </h2>
              <p className="card-subtitle" style={{ marginBottom: 0 }}>
                Stored query embeddings & cached responses in SQLite
              </p>
            </div>
            <button className="btn btn-danger" onClick={handleClearCache}>
              <Eraser size={14} /> Clear Cache
            </button>
          </div>

          <div className="table-wrap" style={{ maxHeight: 320, overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>Query</th>
                  <th>Tier</th>
                  <th>Hits</th>
                  <th>Top Sim</th>
                </tr>
              </thead>
              <tbody>
                {cacheEntries.length === 0 ? (
                  <tr>
                    <td colSpan={4} style={{ color: "var(--muted)", textAlign: "center" }}>
                      No semantic cache entries stored yet.
                    </td>
                  </tr>
                ) : (
                  cacheEntries.map((c) => (
                    <tr key={c.id}>
                      <td>{c.query_text}</td>
                      <td>
                        <span
                          className={`badge ${
                            c.model_tier === "fast" ? "badge-fast" : "badge-strong"
                          }`}
                        >
                          {c.model_name}
                        </span>
                      </td>
                      <td>{c.hit_count}</td>
                      <td>{c.retrieval_top_score.toFixed(3)}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <h2 className="card-title">Indexed Knowledge Base ({docs.length} Documents)</h2>
        <p className="card-subtitle">
          Pre-loaded enterprise RAG corpus plus any custom documents you ingest
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Title</th>
                <th>Type</th>
                <th>Chunks</th>
                <th>Size</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.id}>
                  <td>#{d.id}</td>
                  <td>
                    <strong>{d.title}</strong>
                  </td>
                  <td>
                    <span className="badge badge-baseline">{d.source_type}</span>
                  </td>
                  <td>{d.chunk_count}</td>
                  <td>{d.char_count.toLocaleString()} chars</td>
                  <td>
                    <button
                      className="btn btn-danger"
                      style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                      onClick={() => void handleDeleteDoc(d.id, d.title)}
                    >
                      <Trash2 size={13} /> Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
