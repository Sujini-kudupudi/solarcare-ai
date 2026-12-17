"""Local cross-encoder reranking. The model is loaded once and cached."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol, Sequence

from .utils import get_logger

logger = get_logger("reranker")


class RerankerError(RuntimeError):
    """The reranking model failed to load or run."""


class Reranker(Protocol):
    def rerank(self, query: str, passages: Sequence[str], top_k: int) -> list[tuple[int, float]]: ...


@lru_cache(maxsize=4)
def _load_cross_encoder(model_name: str):
    try:
        from sentence_transformers import CrossEncoder
    except Exception as exc:  # pragma: no cover
        raise RerankerError(
            "sentence-transformers is not installed. Run: pip install -r requirements.txt"
        ) from exc
    try:
        logger.info("Loading reranker model '%s' (cached after first load)", model_name)
        return CrossEncoder(model_name, device="cpu")
    except Exception as exc:  # noqa: BLE001
        raise RerankerError(
            f"Could not load reranker model '{model_name}'. Details: {exc}"
        ) from exc


class LocalReranker:
    """Cross-encoder reranker: returns [(original_index, score), ...] best first."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name

    @property
    def model(self):
        return _load_cross_encoder(self.model_name)

    def rerank(self, query: str, passages: Sequence[str], top_k: int) -> list[tuple[int, float]]:
        if not passages:
            return []
        try:
            scores = self.model.predict([(query, p) for p in passages])
            ranked = sorted(
                ((i, float(s)) for i, s in enumerate(scores)), key=lambda x: x[1], reverse=True
            )
            return ranked[:top_k]
        except Exception as exc:  # noqa: BLE001
            raise RerankerError(f"Reranking failed: {exc}") from exc


@lru_cache(maxsize=4)
def get_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> LocalReranker:
    return LocalReranker(model_name)
