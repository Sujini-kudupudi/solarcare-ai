"""Local sentence-transformer embeddings. Models are loaded once and cached."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol, Sequence

from .utils import get_logger

logger = get_logger("embeddings")


class EmbeddingError(RuntimeError):
    """The local embedding model could not be loaded or run."""


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


@lru_cache(maxsize=4)
def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - import failure
        raise EmbeddingError(
            "sentence-transformers is not installed. Run: pip install -r requirements.txt"
        ) from exc
    try:
        logger.info("Loading embedding model '%s' (cached after first load)", model_name)
        return SentenceTransformer(model_name, device="cpu")
    except Exception as exc:  # noqa: BLE001 - download/network errors vary
        raise EmbeddingError(
            f"Could not load embedding model '{model_name}'. Check your internet connection "
            f"for the first download and the model name. Details: {exc}"
        ) from exc


class LocalEmbedder:
    """Normalised, local embeddings from Hugging Face sentence-transformers."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name

    @property
    def model(self):
        return _load_model(self.model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self.model.encode(
                list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False
            )
            return [v.tolist() for v in vectors]
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=4)
def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> LocalEmbedder:
    """Return a cached embedder instance (the underlying model is cached too)."""
    return LocalEmbedder(model_name)
