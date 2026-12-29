from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = Path(os.getenv("RAG_DB_PATH", str(DATA_DIR / "rag_optimizer.db")))


class ModelTierConfig(BaseModel):
    tier: Literal["fast", "strong"]
    model_name: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    base_latency_ms: float
    tokens_per_second: float


class OptimizerConfig(BaseModel):
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    chunk_size: int = Field(default=480, ge=150, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=400)
    top_k: int = Field(default=4, ge=1, le=12)

    # Semantic cache settings
    cache_enabled: bool = Field(default=True)
    cache_similarity_threshold: float = Field(default=0.87, ge=0.5, le=0.99)
    cache_ttl_seconds: int = Field(default=86400, ge=60)

    # Model routing settings
    routing_enabled: bool = Field(default=True)
    complexity_threshold: float = Field(default=0.36, ge=0.0, le=1.0)
    confidence_threshold: float = Field(default=0.42, ge=0.0, le=1.0)

    # Model tier pricing & performance profiles
    fast_tier: ModelTierConfig = Field(
        default_factory=lambda: ModelTierConfig(
            tier="fast",
            model_name=os.getenv("FAST_MODEL_NAME", "gpt-4o-mini"),
            input_cost_per_1m=0.15,
            output_cost_per_1m=0.60,
            base_latency_ms=145.0,
            tokens_per_second=110.0,
        )
    )
    strong_tier: ModelTierConfig = Field(
        default_factory=lambda: ModelTierConfig(
            tier="strong",
            model_name=os.getenv("STRONG_MODEL_NAME", "gpt-4o"),
            input_cost_per_1m=2.50,
            output_cost_per_1m=10.00,
            base_latency_ms=420.0,
            tokens_per_second=48.0,
        )
    )

    # Optional live OpenAI-compatible LLM integration
    llm_provider: Literal["demo", "openai_compatible"] = Field(
        default="openai_compatible" if os.getenv("OPENAI_API_KEY") else "demo"
    )
    openai_base_url: str = Field(
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    openai_api_key: str = Field(default=os.getenv("OPENAI_API_KEY", ""))
