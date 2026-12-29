from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .config import DB_PATH, OptimizerConfig


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS app_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'text',
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                norm REAL NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);

            CREATE TABLE IF NOT EXISTS semantic_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                query_embedding BLOB NOT NULL,
                query_norm REAL NOT NULL,
                answer_text TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                model_tier TEXT NOT NULL,
                model_name TEXT NOT NULL,
                retrieval_top_score REAL NOT NULL,
                corpus_version INTEGER NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pipeline_mode TEXT NOT NULL,
                query_text TEXT NOT NULL,
                route_decision TEXT NOT NULL,
                route_reason TEXT NOT NULL,
                model_used TEXT NOT NULL,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                cache_similarity REAL,
                matched_cache_query TEXT,
                retrieval_top_score REAL NOT NULL,
                complexity_score REAL NOT NULL,
                latency_ms REAL NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                citations_json TEXT NOT NULL,
                answer_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS benchmark_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                total_questions INTEGER NOT NULL,
                config_json TEXT NOT NULL,
                summary_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS benchmark_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                question_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                question_text TEXT NOT NULL,
                expected_answer TEXT NOT NULL,
                expected_doc_title TEXT NOT NULL,
                is_cache_probe INTEGER NOT NULL DEFAULT 0,
                cache_probe_of INTEGER,
                baseline_answer TEXT NOT NULL,
                baseline_citations_json TEXT NOT NULL,
                baseline_model TEXT NOT NULL,
                baseline_latency_ms REAL NOT NULL,
                baseline_cost_usd REAL NOT NULL,
                baseline_quality REAL NOT NULL,
                optimized_answer TEXT NOT NULL,
                optimized_citations_json TEXT NOT NULL,
                optimized_route TEXT NOT NULL,
                optimized_route_reason TEXT NOT NULL,
                optimized_model TEXT NOT NULL,
                optimized_cache_hit INTEGER NOT NULL,
                optimized_cache_similarity REAL,
                optimized_matched_query TEXT,
                optimized_cache_correct INTEGER,
                optimized_latency_ms REAL NOT NULL,
                optimized_cost_usd REAL NOT NULL,
                optimized_quality REAL NOT NULL,
                FOREIGN KEY (run_id) REFERENCES benchmark_runs(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_benchmark_results_run_id ON benchmark_results(run_id);
            """
        )

        # Initialize corpus_version & default config if missing
        cur = conn.execute("SELECT value FROM app_state WHERE key = 'corpus_version'")
        if cur.fetchone() is None:
            conn.execute(
                "INSERT INTO app_state (key, value) VALUES ('corpus_version', '1')"
            )

        cur = conn.execute("SELECT value FROM app_state WHERE key = 'config'")
        if cur.fetchone() is None:
            conn.execute(
                "INSERT INTO app_state (key, value) VALUES ('config', ?)",
                (OptimizerConfig().model_dump_json(),),
            )


def get_corpus_version(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT value FROM app_state WHERE key = 'corpus_version'"
    ).fetchone()
    return int(row["value"]) if row else 1


def bump_corpus_version(conn: sqlite3.Connection) -> int:
    new_version = get_corpus_version(conn) + 1
    conn.execute(
        "INSERT OR REPLACE INTO app_state (key, value) VALUES ('corpus_version', ?)",
        (str(new_version),),
    )
    return new_version


def load_config(conn: sqlite3.Connection) -> OptimizerConfig:
    row = conn.execute("SELECT value FROM app_state WHERE key = 'config'").fetchone()
    if row is None:
        return OptimizerConfig()
    return OptimizerConfig.model_validate(json.loads(row["value"]))


def save_config(conn: sqlite3.Connection, cfg: OptimizerConfig) -> OptimizerConfig:
    conn.execute(
        "INSERT OR REPLACE INTO app_state (key, value) VALUES ('config', ?)",
        (cfg.model_dump_json(),),
    )
    return cfg
