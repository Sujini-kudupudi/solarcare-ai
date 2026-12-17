"""Central configuration. All values can be overridden with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings."""

    # LLM
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 1400

    # Local models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    retrieval_top_k: int = 5
    semantic_candidates: int = 12
    bm25_candidates: int = 12
    rrf_k: int = 60
    rerank_candidates: int = 12
    min_rerank_score: float = 0.0
    min_semantic_score: float = 0.35
    max_context_chars: int = 9000
    max_history_turns: int = 2

    # Comparison
    comparison_top_k: int = 4
    comparison_batch_size: int = 6

    # Paths
    project_root: Path = PROJECT_ROOT
    chroma_path: Path = PROJECT_ROOT / "storage" / "chroma"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    evaluation_dir: Path = PROJECT_ROOT / "evaluation"

    # Logging
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    @classmethod
    def from_env(cls) -> "AppConfig":
        """Build a config object from environment variables and .env."""
        root = PROJECT_ROOT

        def path(name: str, default: str) -> Path:
            value = os.getenv(name, default).strip() or default
            p = Path(value)
            return p if p.is_absolute() else root / p

        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.1),
            llm_max_output_tokens=_env_int("LLM_MAX_OUTPUT_TOKENS", 1400, 128),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ).strip(),
            reranker_model=os.getenv(
                "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ).strip(),
            enable_reranker=_env_bool("ENABLE_RERANKER", True),
            chunk_size=_env_int("CHUNK_SIZE", 1000, 200),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 150, 0),
            retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 5, 1),
            semantic_candidates=_env_int("SEMANTIC_CANDIDATES", 12, 1),
            bm25_candidates=_env_int("BM25_CANDIDATES", 12, 1),
            rrf_k=_env_int("RRF_K", 60, 1),
            rerank_candidates=_env_int("RERANK_CANDIDATES", 12, 1),
            min_rerank_score=_env_float("MIN_RERANK_SCORE", 0.0),
            min_semantic_score=_env_float("MIN_SEMANTIC_SCORE", 0.35),
            max_context_chars=_env_int("MAX_CONTEXT_CHARS", 9000, 1000),
            max_history_turns=_env_int("MAX_HISTORY_TURNS", 2, 0),
            comparison_top_k=_env_int("COMPARISON_TOP_K", 4, 1),
            comparison_batch_size=_env_int("COMPARISON_BATCH_SIZE", 6, 1),
            chroma_path=path("CHROMA_PATH", "storage/chroma"),
            raw_dir=path("DATA_RAW_DIR", "data/raw"),
            processed_dir=path("DATA_PROCESSED_DIR", "data/processed"),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        )

    # ------------------------------------------------------------------
    def with_overrides(self, **changes: Any) -> "AppConfig":
        """Return a copy with runtime overrides (used by the Settings page)."""
        clean = {k: v for k, v in changes.items() if v is not None and hasattr(self, k)}
        return replace(self, **clean)

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def registry_path(self) -> Path:
        return self.processed_dir / "registry.json"

    @property
    def usage_path(self) -> Path:
        return self.processed_dir / "usage.json"

    @property
    def eval_results_path(self) -> Path:
        return self.evaluation_dir / "results.json"

    def ensure_dirs(self) -> None:
        for d in (self.chroma_path, self.raw_dir, self.processed_dir, self.evaluation_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_config() -> AppConfig:
    """Fresh config from the current environment."""
    return AppConfig.from_env()
