from __future__ import annotations

import hashlib
import logging
import os
import re
from functools import lru_cache
from typing import Iterable

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Sentence Transformers wrapper with automatic ONNX Runtime backend fallback."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._st_model = None
        self._ort_session = None
        self._ort_tokenizer = None
        self._ort_input_names: set[str] = set()
        self._use_fallback = False
        self._fallback_dim = 384
        self.backend_kind = "uninitialized"

    def _ensure_loaded(self) -> None:
        if (
            self._st_model is not None
            or self._ort_session is not None
            or self._use_fallback
        ):
            return

        # 1. Standard PyTorch SentenceTransformer
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
            self.backend_kind = "sentence_transformers"
            logger.info("Loaded SentenceTransformer model: %s", self.model_name)
            return
        except Exception as st_exc:
            logger.info(
                "PyTorch SentenceTransformer unavailable (%s); trying ONNX Runtime for %s",
                st_exc,
                self.model_name,
            )

        # 2. Official Hugging Face ONNX Runtime backend (exact same transformer weights)
        try:
            from huggingface_hub import hf_hub_download
            import onnxruntime as ort
            from tokenizers import Tokenizer

            repo_id = (
                self.model_name
                if "/" in self.model_name
                else f"sentence-transformers/{self.model_name}"
            )
            tok_path = hf_hub_download(repo_id, "tokenizer.json")
            onnx_path = hf_hub_download(repo_id, "onnx/model.onnx")

            tok = Tokenizer.from_file(tok_path)
            tok.enable_truncation(max_length=256)
            tok.enable_padding(pad_id=0, pad_token="[PAD]")

            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self._ort_tokenizer = tok
            self._ort_session = sess
            self._ort_input_names = {inp.name for inp in sess.get_inputs()}
            self.backend_kind = "onnxruntime"
            logger.info("Loaded ONNX SentenceTransformer model: %s", repo_id)
            return
        except Exception as ort_exc:
            if os.getenv("ALLOW_EMBEDDING_FALLBACK", "0") == "1":
                logger.warning(
                    "Falling back to deterministic hashed embeddings (%s): %s",
                    self.model_name,
                    ort_exc,
                )
                self._use_fallback = True
                self.backend_kind = "hashed_fallback"
            else:
                raise RuntimeError(
                    f"Failed to load SentenceTransformer '{self.model_name}' via PyTorch or ONNX: {ort_exc}"
                ) from ort_exc

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, self._fallback_dim), dtype=np.float32)

        self._ensure_loaded()
        if self._st_model is not None:
            vectors = self._st_model.encode(
                items,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype=np.float32)

        if self._ort_session is not None and self._ort_tokenizer is not None:
            return self._embed_onnx(items)

        return self._hashed_embeddings(items)

    def _embed_onnx(self, items: list[str]) -> np.ndarray:
        encs = self._ort_tokenizer.encode_batch(items)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._ort_input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)

        token_embeddings = self._ort_session.run(None, feed)[0]
        mask_exp = attention_mask[:, :, None].astype(np.float32)
        summed = (token_embeddings * mask_exp).sum(axis=1)
        counts = np.clip(mask_exp.sum(axis=1), 1e-9, None)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, 1e-9, None)
        return np.asarray(normalized, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]

    def _hashed_embeddings(self, items: list[str]) -> np.ndarray:
        mat = np.zeros((len(items), self._fallback_dim), dtype=np.float32)
        for row_idx, text in enumerate(items):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            features = list(tokens)
            for i in range(len(tokens) - 1):
                features.append(f"{tokens[i]}_{tokens[i+1]}")
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self._fallback_dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row_idx, idx] += sign
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0:
                mat[row_idx] /= norm
        return mat


@lru_cache(maxsize=4)
def get_embedding_service(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingService:
    return EmbeddingService(model_name=model_name)


def vector_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)
