---
title: Semantic RAG Optimizer
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Semantic RAG Optimizer

An end-to-end Retrieval-Augmented Generation (RAG) application and optimization workbench built with **Python, FastAPI, React, TypeScript, Sentence Transformers, and SQLite**.

It combines **document ingestion**, **exact vectorized semantic retrieval**, **citation-grounded responses**, **SQLite-backed semantic caching**, **configurable two-tier model routing**, and a **50-question benchmark & analytics suite** to quantify cost, cache correctness, answer quality, and `p50`/`p95` latency trade-offs.

---

## Table of Contents

- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Demo Benchmark Results](#demo-benchmark-results)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Configuration & Live LLM Mode](#configuration--live-llm-mode)
- [API Reference](#api-reference)
- [Running Tests](#running-tests)

---

## Key Features

- **Document Ingestion & Semantic Retrieval**
  - Ingests raw text, Markdown, `.pdf`, and `.json` files via boundary-aware overlapping chunking (`480` characters, `80`-character overlap by default).
  - Embeds chunks into 384-dimensional L2-normalized `float32` vectors using `sentence-transformers/all-MiniLM-L6-v2` (with automatic `onnxruntime` + `tokenizers` fallback when PyTorch/regex native extensions are unavailable or restricted by OS policy).
  - Performs exact vectorized NumPy cosine similarity search (`M @ q`) over SQLite-stored chunk embeddings with zero approximate-index recall loss.

- **Citation-Based Responses**
  - Grounds every answer in retrieved context with inline bracket citations (`[1]`, `[2]`, ...) mapped to source document title, chunk index, cosine similarity score, and snippet.
  - Works out of the box in **Demo Mode** (deterministic extractive citation synthesis, no API key required) or via any **OpenAI-compatible Chat Completions endpoint**.

- **Semantic Caching with Collision Protection**
  - Embeds incoming queries and searches `semantic_cache` in SQLite (`WAL` mode) against active entries matching the current `corpus_version` and TTL.
  - Includes a **qualifier-mismatch guard** that compares numeric identifiers and domain qualifiers (e.g., `free`/`pro`/`enterprise`, `v1`/`v2`, `p50`/`p95`/`p99`, `read`/`write`) so near-miss queries do not falsely collide in cache.
  - Automatically increments `corpus_version` whenever a document is ingested or deleted, invalidating stale cached responses without blocking concurrent reads.

- **Configurable Model Routing**
  - Routes uncached queries between a **fast tier** (default `gpt-4o-mini`, `$0.15 / 1M` input, `$0.60 / 1M` output) and a **strong tier** (default `gpt-4o`, `$2.50 / 1M` input, `$10.00 / 1M` output).
  - Evaluates query `complexity_score` (token length, analytical/comparison keywords, multi-clause cues), top-1 retrieval confidence, and cross-document synthesis across closely ranked chunks.

- **50-Question Benchmark & Analytics Dashboard**
  - Compares **Baseline** (no semantic cache, always strong tier) against **Optimized** (semantic cache + model router) across 50 curated factual, complex analytical, and paraphrased cache-probe questions.
  - Tracks **cost reduction %**, **cache hit rate & cache precision** (true positives vs. false-positive semantic collisions), **answer quality retention**, and **`p50`/`p95` latency** overall and by route (`cache_hit`, `fast_tier`, `strong_tier`).

---

## How It Works

### 1. End-to-End Query Pipeline

```mermaid
flowchart TD
    Q["Incoming Query"] --> E["Embed Query (all-MiniLM-L6-v2)"]
    E --> C{"Semantic Cache Lookup\n(Optimized Mode & sim >= 0.87\n& no qualifier mismatch)"}
    C -- "Cache Hit" --> CH["Return Cached Answer + Citations\n($0.00 cost · ~26 ms)"]
    C -- "Cache Miss" --> R["Vector Retrieval in SQLite\n(Exact Cosine Top-K)"]
    R --> D{"Model Router\n(complexity >= 0.36 OR\ntop_score < 0.42 OR\ncross-doc synthesis?)"}
    D -- "Simple & High Confidence" --> F["Fast Tier Generation\n(gpt-4o-mini)"]
    D -- "Complex / Low Confidence" --> S["Strong Tier Generation\n(gpt-4o)"]
    F --> W["Store in semantic_cache\n& Log Telemetry"]
    S --> W
```

### 2. Routing & Quality Scoring Logic

- **Query Complexity (`router.py`)**: Computes a normalized score in `[0.0, 1.0]` combining word length, multi-hop/analytical keywords (`compare`, `trade-off`, `analyze`, `evaluate`, `synthesize`, `explain why`, `explain how`, etc.), and compound clause markers.
- **Model Escalation**:
  - **Baseline**: Routes 100% of queries to `strong_tier` with caching disabled.
  - **Optimized**: Serves semantic hits directly from cache (`$0.00`), routes simple high-confidence queries to `fast_tier`, and escalates queries with `complexity_score >= complexity_threshold`, `retrieval_top_score < confidence_threshold`, or cross-document synthesis to `strong_tier`.
- **Benchmark Quality Evaluation (`benchmark.py`)**: Scores each answer in `[0.0, 1.0]` using `0.50 * semantic_similarity(answer, expected)` + `0.35 * key_term_recall` + `0.15 * citation_presence`.

### 3. Dashboard Views

1. **Query Workbench** — Run side-by-side Baseline vs. Optimized queries, inspect inline `[n]` citations, and compare latency, token usage, routing reason, and per-query cost savings.
2. **Benchmark & Analytics** — Execute the 50-question benchmark suite and explore Recharts visualizations for `p50`/`p95` latency, route breakdown, per-category quality retention, cache probe correctness, and the full 50-question trace table.
3. **Knowledge Base & Cache** — Browse indexed documents, paste or upload `.txt`/`.md`/`.pdf`/`.json` files, delete documents (triggering `corpus_version` invalidation), and inspect or clear `semantic_cache`.
4. **Router & Policy** — Tune `cache_similarity_threshold`, `cache_ttl_seconds`, `top_k`, `complexity_threshold`, `confidence_threshold`, model pricing, and optional live OpenAI-compatible credentials.

---

## Demo Benchmark Results

Results recorded on the built-in 8-document corpus (`28` chunks) across the 50-question benchmark suite in Demo Mode:

| Metric | Baseline | Optimized | Delta / Notes |
| --- | ---: | ---: | --- |
| **Total Estimated Cost (50 Qs)** | `$0.110055` | `$0.040887` | **62.85% cost reduction** |
| **Semantic Cache Hit Rate** | `0.0%` | **`14.0%`** (`7/50`) | `7` hits, `0` false positives (**100.0% precision**) |
| **Routing Breakdown** | `50` strong | `7` cache · `26` fast · `17` strong | `66%` offloaded from strong tier |
| **Average Answer Quality** | `0.8031` | `0.8217` | **102.31% quality retention** |
| **p50 Latency** | `2490.43 ms` | **`747.31 ms`** | **~70% lower median latency** |
| **p95 Latency** | `3420.85 ms` | `3318.10 ms` | Cache hit p50: `26.30 ms` · Fast tier p50: `674.21 ms` |

---

## Project Structure

```text
semantic-rag-optimizer/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── analytics.py        # Live query telemetry + benchmark trade-off aggregations
│   │   ├── benchmark.py        # 50-question benchmark runner, quality & cache-precision scorer
│   │   ├── benchmark_data.py   # 50 curated factual, complex, and cache-probe questions
│   │   ├── cache.py            # SQLite semantic cache + qualifier-mismatch guard
│   │   ├── config.py           # Pydantic settings, tier pricing, thresholds, LLM provider config
│   │   ├── corpus.py           # Pre-loaded 8-document enterprise RAG knowledge base
│   │   ├── db.py               # SQLite schema, WAL setup, corpus_version & config persistence
│   │   ├── embeddings.py       # SentenceTransformer + ONNX Runtime all-MiniLM-L6-v2 embedder
│   │   ├── generator.py        # Citation-grounded demo synthesizer & OpenAI-compatible client
│   │   ├── ingestion.py        # Text/MD/PDF/JSON parser, chunker, and SQLite indexer
│   │   ├── main.py             # FastAPI app, lifespan warmup, REST endpoints, static UI mount
│   │   ├── pipeline.py         # End-to-end RAG execution & query logging
│   │   ├── retrieval.py        # Vectorized cosine top-k retrieval & citation formatter
│   │   ├── router.py           # Complexity scorer & confidence-aware model router
│   │   └── schemas.py          # Pydantic request/response contracts
│   ├── tests/
│   │   └── test_rag_optimizer.py
│   ├── pytest.ini
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── BenchmarkAnalytics.tsx
│   │   │   ├── CorpusManager.tsx
│   │   │   ├── QueryWorkbench.tsx
│   │   │   └── RouterConfigPanel.tsx
│   │   ├── api.ts
│   │   ├── App.tsx
│   │   ├── main.tsx
│   │   ├── styles.css
│   │   └── types.ts
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── tsconfig.node.json
│   └── vite.config.ts
└── README.md
```

---

## Setup & Installation

### Prerequisites

- **Python** 3.11+ (tested on Python 3.14)
- **Node.js** 18+ and **npm**

### 1. Backend Setup

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
```

> **Note:** On first startup, the backend downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face into your local cache (`~/.cache/huggingface/`) and automatically seeds the 8 demo documents into `backend/data/rag_optimizer.db`.

### 2. Frontend Setup

```bash
cd frontend
npm install
```
*(On Windows PowerShell if `npm.ps1` execution policy is restricted, use `npm.cmd install`.)*

### 3. Running the Application

#### Option A: Single-Server Mode (Production Build Served by FastAPI)

1. Build the frontend bundle:
   ```bash
   cd frontend
   npm run build
   ```
2. Start the FastAPI server from the repository root:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
   ```
3. Open **http://127.0.0.1:8000** in your browser. FastAPI automatically serves `frontend/dist` when present.

#### Option B: Development Mode (Hot Reload)

1. Start the backend API:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000
   ```
2. In a second terminal, start the Vite dev server (proxies `/api/*` to `http://127.0.0.1:8000`):
   ```bash
   cd frontend
   npm run dev
   ```
3. Open **http://localhost:5173**.

---

## Configuration & Live LLM Mode

By default, the application runs in **Demo Mode** (`llm_provider = "demo"`), using real `all-MiniLM-L6-v2` embeddings and grounded extractive citation synthesis without requiring external API keys.

To connect a live OpenAI-compatible provider (OpenAI, OpenRouter, Azure OpenAI, vLLM, Ollama, etc.), set environment variables before launching Uvicorn **or** configure them in the **Router & Policy** tab in the UI:

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | `""` | Enables `openai_compatible` provider mode when set |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL for `/chat/completions` |
| `FAST_MODEL_NAME` | `gpt-4o-mini` | Model identifier for fast-tier routing |
| `STRONG_MODEL_NAME` | `gpt-4o` | Model identifier for strong-tier & baseline routing |
| `RAG_DB_PATH` | `backend/data/rag_optimizer.db` | Path to the SQLite database file |
| `SEED_DEMO_BENCHMARK` | `0` | Set to `1` to run the 50-question demo benchmark automatically on first boot |

---

## Deploy on Hugging Face Spaces

This repository includes a multi-stage [Dockerfile](Dockerfile) configured for **Hugging Face Docker Spaces** (`app_port: 7860`, pre-cached `all-MiniLM-L6-v2` ONNX weights, and automatic demo corpus + 50-question benchmark seeding):

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) and choose **Docker** as the Space SDK (Free CPU Basic hardware works).
2. Either push this repository directly to your Space's Git URL:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<your-space-name>
   git push space main
   ```
   **Or** connect your GitHub repository / upload the project files via the Hugging Face Space **Files** tab.
3. Optional: add `OPENAI_API_KEY` as a **Repository Secret** in the Space **Settings** tab if you want live LLM responses instead of Demo Mode.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | SQLite health, embedding model status, `corpus_version`, and counts |
| `GET` / `PUT` | `/api/config` | Read or update cache thresholds, routing policy, and tier pricing |
| `GET` / `POST` | `/api/documents` | List indexed documents or ingest raw text/markdown |
| `POST` | `/api/documents/upload` | Upload and index `.txt`, `.md`, `.pdf`, or `.json` files |
| `DELETE` | `/api/documents/{document_id}` | Delete document and bump `corpus_version` (invalidates cache) |
| `POST` | `/api/query` | Run a query in `baseline` or `optimized` mode |
| `POST` | `/api/query/compare` | Run Baseline and Optimized side-by-side and return savings/deltas |
| `GET` | `/api/queries` | Retrieve recent query execution logs |
| `GET` / `DELETE` | `/api/cache` | Inspect active semantic cache entries or clear the cache |
| `GET` | `/api/benchmarks` | List historical 50-question benchmark runs |
| `POST` | `/api/benchmarks/run` | Execute the 50-question benchmark suite and persist results |
| `GET` | `/api/benchmarks/{run_id}` | Fetch summary and per-question trace for a benchmark run |
| `GET` | `/api/analytics` | Combined live telemetry, routing breakdown, quality, and latency stats |

---

## Running Tests

Run the pytest suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -v
```

The test suite verifies:
- Boundary-aware text chunking
- Query complexity scoring (`factual` vs. `complex`)
- Document ingestion, semantic cache hits, qualifier-mismatch collision protection, and `corpus_version` cache invalidation
- End-to-end 50-question benchmark execution (`14.0%` cache hit rate, `100.0%` cache precision, `>= 50%` cost reduction, `>= 90%` quality retention, improved `p50` latency)
- FastAPI endpoint health and document listing via `TestClient`
