"""Local sentence-embedding encoder for the L3 vector index.

Embeddings are computed only with a local sentence-transformers model
(default BAAI/bge-small-zh-v1.5, 512-dim); no remote embedding API is used.
EMBEDDING_LOCAL_MODEL may name a different local model.
"""
import logging
import os
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-zh-v1.5"
# Vectors from different model revisions are not comparable: changing this needs a re-index.
DEFAULT_LOCAL_MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
_LOCAL_MODEL = None
_LOCAL_DIM = 512


class EmbeddingEncoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...

    @property
    def dimension(self) -> int: ...


def _get_local_model():
    global _LOCAL_MODEL
    if _LOCAL_MODEL is None:
        from sentence_transformers import SentenceTransformer

        model_name = os.environ.get("EMBEDDING_LOCAL_MODEL") or DEFAULT_LOCAL_MODEL
        revision = DEFAULT_LOCAL_MODEL_REVISION if model_name == DEFAULT_LOCAL_MODEL else None
        logger.info("Loading local embedding model: %s (revision %s)", model_name, revision or "default")
        _LOCAL_MODEL = SentenceTransformer(model_name, revision=revision)
    return _LOCAL_MODEL


class _LocalEncoder:
    def __init__(self) -> None:
        self._model = _get_local_model()

    def encode(self, texts: list[str]) -> np.ndarray:
        result = self._model.encode(texts, normalize_embeddings=True)
        if result.ndim == 1:
            result = np.expand_dims(result, axis=0)
        return result.astype(np.float32)

    @property
    def dimension(self) -> int:
        # Ask the loaded model: EMBEDDING_LOCAL_MODEL may not be the 512-dim default.
        # sentence-transformers >= 6 renamed get_sentence_embedding_dimension.
        getter = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension
        dim = getter()
        return int(dim) if dim else _LOCAL_DIM


def create_encoder() -> EmbeddingEncoder:
    return _LocalEncoder()


def embed(texts: list[str]) -> np.ndarray:
    return _get_cached_encoder().encode(texts)


def encoder_dimension() -> int:
    return _get_cached_encoder().dimension


_ENCODER_CACHE: EmbeddingEncoder | None = None


def _get_cached_encoder() -> EmbeddingEncoder:
    global _ENCODER_CACHE
    if _ENCODER_CACHE is None:
        _ENCODER_CACHE = create_encoder()
    return _ENCODER_CACHE
