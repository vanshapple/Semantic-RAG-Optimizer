from __future__ import annotations

import sqlite3

from .config import OptimizerConfig
from .ingestion import ingest_document
from .schemas import DocumentCreate

DEMO_DOCUMENTS: list[DocumentCreate] = [
    DocumentCreate(
        title="API Gateway & Rate Limiting Policy",
        source_type="markdown",
        metadata={"domain": "platform", "owner": "api-infra"},
        content="""
The API Gateway enforces token-bucket rate limits across three tenant tiers. Free tier accounts receive 60 requests per minute with a burst allowance of 15 requests. Pro tier accounts receive 600 requests per minute with a burst allowance of 120 requests. Enterprise tier accounts receive 5,000 requests per minute with a burst allowance of 800 requests.

Write endpoints such as POST /v2/ingest and DELETE /v2/documents enforce stricter write quotas capped at 20 percent of the tenant read limit. Whenever a client exceeds its bucket quota, the gateway returns HTTP 429 Too Many Requests with a Retry-After header in seconds and an X-RateLimit-Reset Unix timestamp.

Upstream circuit breakers protect downstream inference workers. The circuit breaker trips open after 5 consecutive 5xx upstream failures within a 30-second sliding window. Once open, it stays open for 45 seconds before entering half-open recovery probe mode, allowing 3 canary requests before closing.

API v1 was deprecated on October 1, 2026 and returns HTTP 410 Gone. API v2 requires bearer JWT tokens signed with RS256 and enforces a 15-minute access token TTL alongside 7-day rotating refresh tokens.
""".strip(),
    ),
    DocumentCreate(
        title="Semantic Caching Architecture",
        source_type="markdown",
        metadata={"domain": "rag-core", "owner": "ml-systems"},
        content="""
The Semantic Cache intercepts incoming queries before retrieval and LLM generation. Each query is encoded with the all-MiniLM-L6-v2 Sentence Transformer into a 384-dimensional L2-normalized float32 vector and persisted in SQLite with WAL journaling enabled.

By default, the semantic cache triggers a hit when cosine similarity against a cached query reaches or exceeds 0.87. Queries scoring below 0.87 bypass the cache, execute full vector retrieval and model generation, and write their answer back to the cache table. Default cache entry TTL is 86,400 seconds (24 hours).

Every cache entry stores a corpus_version integer. Whenever a document is ingested or deleted, the system increments corpus_version, automatically invalidating prior cache entries without blocking concurrent reads.

Semantic collision risk arises when two prompts share high surface overlap while differing on a critical qualifier such as API v1 versus API v2, read limits versus write quotas, or p95 versus p99 latency. Keeping the similarity threshold at or above 0.87 minimizes false-positive cache collisions while capturing roughly 14 percent to 22 percent hit rates on repetitive enterprise query workloads.
""".strip(),
    ),
    DocumentCreate(
        title="Configurable Model Routing Playbook",
        source_type="markdown",
        metadata={"domain": "optimization", "owner": "ml-systems"},
        content="""
The Configurable Model Router balances answer quality against inference cost across two LLM tiers. The fast tier runs gpt-4o-mini priced at $0.15 per 1M input tokens and $0.60 per 1M output tokens with roughly 145 ms base latency. The strong tier runs gpt-4o priced at $2.50 per 1M input tokens and $10.00 per 1M output tokens with roughly 420 ms base latency.

Routing decisions combine a deterministic query complexity scorer with retrieval confidence. Complexity scoring inspects token length, multi-hop analytical keywords (such as compare, trade-off, architecture, evaluate, and synthesize), and multi-clause conjunctions.

When complexity_score is below 0.48 and top-1 retrieval similarity is at least 0.42, the router dispatches the request to the fast tier. Queries with complexity_score at or above 0.48, low retrieval confidence below 0.42, or cross-document synthesis across closely ranked chunks escalate to the strong tier.

Combining semantic caching (eliminating LLM spend completely on hits) with complexity-confidence routing typically achieves 55 percent to 70 percent total cost reduction compared to an always-strong baseline while preserving over 96 percent answer quality.
""".strip(),
    ),
    DocumentCreate(
        title="Vector Indexing & Retrieval Tuning",
        source_type="markdown",
        metadata={"domain": "retrieval", "owner": "search-team"},
        content="""
Document ingestion splits raw text, markdown, PDF, and JSON payloads into overlapping chunks of 480 characters with an 80-character overlap. The chunker prioritizes paragraph and sentence boundaries so extracted citations stay self-contained and readable.

During semantic retrieval, the engine embeds the user query and computes exact cosine similarity against all L2-normalized chunk embeddings via a single vectorized matrix-vector dot product in NumPy. Because vectors are unit-normalized at ingestion time, exact brute-force search over 100,000 chunks completes in under 12 milliseconds on modern CPUs with zero approximate-index recall degradation.

The default retrieval depth is top_k equals 4 chunks. Raising top_k above 6 increases prompt input token cost linearly and dilutes context precision for single-fact lookups, whereas lowering top_k below 3 can starve multi-document comparison queries.

For dense specification tables or multi-paragraph runbooks, increasing chunk overlap to 120 characters prevents numeric limits from being severed from their qualifying policy names across adjacent chunks.
""".strip(),
    ),
    DocumentCreate(
        title="RAG Evaluation & Analytics Metrics",
        source_type="markdown",
        metadata={"domain": "evaluation", "owner": "applied-ai"},
        content="""
The benchmark framework evaluates baseline versus optimized RAG pipelines across four operational dimensions: estimated cost reduction, semantic cache hit rate and precision, answer quality, and p50/p95 latency.

Citation-based groundedness requires inline bracket references ([1], [2]) linked to retrieved chunk IDs, document titles, and similarity scores. Answer quality scores combine factual keyword recall against reference ground truth, semantic similarity to the expected answer, and valid citation presence.

Cache correctness tracks true-positive hits versus false-positive semantic collisions. Cache precision is defined as correct cache hits divided by total cache hits. A false-positive collision occurs when a cached response answers a different qualifier or version than the incoming question asked.

Latency analytics report both p50 median latency and p95 tail latency across all queries and segmented by route path (cache_hit, fast_tier, strong_tier). Quality retention is computed as optimized average quality divided by baseline average quality expressed as a percentage.
""".strip(),
    ),
    DocumentCreate(
        title="Enterprise Security & RBAC Compliance",
        source_type="markdown",
        metadata={"domain": "security", "owner": "secops"},
        content="""
Platform access follows Role-Based Access Control with three standard roles. Viewer accounts can submit RAG queries and inspect analytics dashboards. Operator accounts can ingest or delete documents, clear the semantic cache, and execute benchmark runs. Admin accounts manage model tier pricing, external API credentials, and audit exports.

All SQLite database backups are encrypted at rest using AES-256-GCM, and external HTTP traffic is restricted to TLS 1.3. Audit logs retain full query traces, routing decisions, and token accounting for 30 days in hot SQLite storage and 90 days in immutable cold object storage.

Before embedding or caching user prompts, a PII redaction middleware strips Social Security numbers, payment card numbers, and bearer authorization tokens. SOC 2 Type II compliance mandates RS256 signing key rotation every 90 days.
""".strip(),
    ),
    DocumentCreate(
        title="Incident Response & SLA Runbook",
        source_type="markdown",
        metadata={"domain": "sre", "owner": "reliability"},
        content="""
Production RAG services commit to a 99.95 percent monthly availability SLA, p95 end-to-end query latency below 1,500 milliseconds, and an unhandled error rate under 0.5 percent.

Severity-1 incidents (complete service outage or data corruption) require on-call acknowledgment within 15 minutes and mitigation within 4 hours. Severity-2 incidents (elevated tail latency or partial tier degradation) allow a 1-hour acknowledgment window.

If upstream strong-tier LLM latency exceeds 3,000 milliseconds for 3 consecutive minutes, on-call operators activate emergency fallback routing by raising complexity_threshold to 0.75, shifting additional traffic onto the fast tier to protect p95 SLA budgets.

Post-incident reviews must be published within 48 hours of resolution and must verify corpus_version consistency and semantic cache invalidation status.
""".strip(),
    ),
    DocumentCreate(
        title="Deployment & Observability Architecture",
        source_type="markdown",
        metadata={"domain": "infrastructure", "owner": "platform-eng"},
        content="""
The application deploys as a FastAPI backend served by Uvicorn with 4 worker processes behind an NGINX reverse proxy, paired with a React 18 TypeScript single-page frontend built with Vite.

The /api/health endpoint verifies SQLite database read/write health, confirms the Sentence Transformer model is loaded, and reports the active corpus_version and indexed chunk count.

OpenTelemetry instrumentation emits nested spans for embed_query, cache_lookup, vector_retrieve, route_decide, and llm_generate. Prometheus alerting rules fire when cache precision drops below 90 percent, p95 latency exceeds 1,400 milliseconds for 5 minutes, or daily estimated inference spend crosses the $250 budget threshold.
""".strip(),
    ),
]


def seed_demo_corpus_if_empty(conn: sqlite3.Connection, cfg: OptimizerConfig) -> int:
    row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
    if row and int(row["cnt"]) > 0:
        return 0
    for doc in DEMO_DOCUMENTS:
        ingest_document(conn, doc, cfg, invalidate_cache=False)
    return len(DEMO_DOCUMENTS)
