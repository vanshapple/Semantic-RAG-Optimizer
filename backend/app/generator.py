from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

import httpx

from .config import ModelTierConfig, OptimizerConfig
from .ingestion import estimate_tokens
from .retrieval import RetrievedChunk
from .schemas import Citation

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "what", "when", "where", "which", "who", "why", "with", "would",
}


@dataclass
class GenerationResult:
    answer_text: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    generation_latency_ms: float


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    tier: ModelTierConfig,
) -> float:
    in_cost = (input_tokens / 1_000_000.0) * tier.input_cost_per_1m
    out_cost = (output_tokens / 1_000_000.0) * tier.output_cost_per_1m
    return round(in_cost + out_cost, 8)


def _tokenize_content(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_-]+", text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    }


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 18]


def _generate_demo_answer(
    query: str,
    chunks: list[RetrievedChunk],
    citations: list[Citation],
    tier: ModelTierConfig,
) -> tuple[str, int, int, float]:
    if not chunks:
        answer = (
            "I could not find relevant context in the indexed knowledge base to answer this question."
        )
        return answer, estimate_tokens(query) + 40, estimate_tokens(answer), tier.base_latency_ms

    q_tokens = _tokenize_content(query)
    scored_sentences: list[tuple[float, int, str]] = []
    seen_norms: set[str] = set()

    for cite_idx, chunk in enumerate(chunks, start=1):
        sentences = _split_sentences(chunk.content)
        for sent in sentences:
            norm_key = re.sub(r"\W+", "", sent.lower())[:90]
            if norm_key in seen_norms:
                continue
            seen_norms.add(norm_key)
            s_tokens = _tokenize_content(sent)
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            # Prefer sentences with concrete figures, policies, or clear explanations
            numeric_bonus = 0.08 if re.search(r"\d", sent) else 0.0
            score = (chunk.similarity * 0.55) + (overlap * 0.45) + numeric_bonus
            scored_sentences.append((score, cite_idx, sent))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)

    max_sentences = 2 if tier.tier == "fast" else 4
    selected = scored_sentences[:max_sentences]
    if not selected:
        first_chunk = chunks[0].content.strip().splitlines()[0]
        answer = f"{first_chunk} [1]"
    else:
        # Keep diversity across citations on strong tier
        chosen: list[tuple[float, int, str]] = []
        used_cites: set[int] = set()
        for item in selected:
            if tier.tier == "strong" and len(chosen) < max_sentences:
                chosen.append(item)
                used_cites.add(item[1])
            elif len(chosen) < max_sentences:
                chosen.append(item)

        if tier.tier == "strong":
            # Pull in an additional distinct source sentence if available
            for item in scored_sentences[max_sentences:]:
                if item[1] not in used_cites and item[0] >= 0.28:
                    chosen[-1] = item
                    break

        formatted_parts = []
        for _, cite_idx, sent in chosen:
            cleaned = sent.rstrip()
            if cleaned.endswith("."):
                formatted_parts.append(f"{cleaned[:-1]} [{cite_idx}].")
            else:
                formatted_parts.append(f"{cleaned} [{cite_idx}]")
        answer = " ".join(formatted_parts)

    # Realistic RAG prompt tokens: system instructions + top-k chunk context + query
    system_prompt_tokens = 180
    context_tokens = sum(c.token_count for c in chunks)
    input_tokens = system_prompt_tokens + context_tokens + estimate_tokens(query)
    output_tokens = estimate_tokens(answer)

    # Deterministic slight jitter per query so p50/p95 percentiles are realistic
    digest = hashlib.blake2b(f"{tier.tier}:{query}".encode("utf-8"), digest_size=2).digest()
    jitter = (int.from_bytes(digest, "little") % 65) - 20
    sim_latency = max(
        45.0,
        tier.base_latency_ms + (output_tokens / tier.tokens_per_second) * 1000.0 + jitter,
    )
    return answer, input_tokens, output_tokens, round(sim_latency, 2)


def _generate_openai_compatible(
    query: str,
    chunks: list[RetrievedChunk],
    tier: ModelTierConfig,
    cfg: OptimizerConfig,
) -> tuple[str, int, int, float]:
    context_blocks = [
        f"[{idx}] ({ch.document_title}, chunk {ch.chunk_index}): {ch.content}"
        for idx, ch in enumerate(chunks, start=1)
    ]
    system_prompt = (
        "You are a precise technical RAG assistant. Answer the user's question using ONLY "
        "the provided context excerpts. Cite supporting facts inline using [1], [2], etc. "
        "If the context is insufficient, state clearly what is missing."
    )
    user_prompt = (
        "Context:\n"
        + "\n\n".join(context_blocks)
        + f"\n\nQuestion: {query}\n\nProvide a grounded answer with inline [n] citations:"
    )

    t0 = time.perf_counter()
    url = cfg.openai_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.openai_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": tier.model_name,
        "temperature": 0.1,
        "max_tokens": 350 if tier.tier == "fast" else 650,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    answer = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    in_tok = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + user_prompt))
    out_tok = int(usage.get("completion_tokens") or estimate_tokens(answer))
    return answer, in_tok, out_tok, round(elapsed_ms, 2)


def generate_cited_answer(
    query: str,
    chunks: list[RetrievedChunk],
    citations: list[Citation],
    tier: ModelTierConfig,
    cfg: OptimizerConfig,
) -> GenerationResult:
    if cfg.llm_provider == "openai_compatible" and cfg.openai_api_key.strip():
        try:
            answer, in_tok, out_tok, latency_ms = _generate_openai_compatible(
                query, chunks, tier, cfg
            )
        except Exception:
            answer, in_tok, out_tok, latency_ms = _generate_demo_answer(
                query, chunks, citations, tier
            )
    else:
        answer, in_tok, out_tok, latency_ms = _generate_demo_answer(
            query, chunks, citations, tier
        )

    cost = compute_cost_usd(in_tok, out_tok, tier)
    return GenerationResult(
        answer_text=answer,
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=cost,
        generation_latency_ms=latency_ms,
    )
