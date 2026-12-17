"""Retrieval building blocks: query cleanup, BM25 keyword search, RRF fusion."""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from rank_bm25 import BM25Okapi

from .utils import estimate_tokens

# ----------------------------------------------------------------------
# Query preprocessing (local, cheap, preserves error codes)
# ----------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*")
_ERROR_CODE_RE = re.compile(
    r"\b(?:E|F|W|A|B|C|P|U|OC|OV|UV|OT|GF|AF|AFCI|ISO|DC|AC|LLC)[-_]?\d{1,4}[A-Za-z]?\b"
)
_ERROR_NUMBER_RE = re.compile(r"\b(?:error|fault)\s*(?:code)?\s*#?\s*(\d{1,4})\b", re.IGNORECASE)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as", "into", "about",
    "and", "or", "but", "if", "then", "than", "so", "this", "that", "these", "those",
    "i", "me", "my", "we", "our", "you", "your", "it", "its", "they", "their",
    "what", "which", "who", "how", "when", "where", "why", "should", "do", "does", "did",
    "can", "could", "would", "will", "please", "tell", "explain", "show", "give",
    "have", "has", "had", "there", "here", "also", "any", "some", "more", "most",
}


def preprocess_query(query: str) -> str:
    """Normalise whitespace/unicode but keep technical identifiers intact."""
    text = unicodedata.normalize("NFKC", query or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_error_codes(query: str) -> list[str]:
    """Return error-code-like identifiers (for example E05, OC-05) in the query."""
    codes: list[str] = []
    for match in _ERROR_CODE_RE.findall(query or ""):
        code = match.upper().replace("_", "-").replace(" ", "")
        if code not in codes:
            codes.append(code)
    for number in _ERROR_NUMBER_RE.findall(query or ""):
        code = f"E{number.zfill(2)}" if len(number) == 1 else number
        if code not in codes and not any(c.endswith(number) for c in codes):
            codes.append(code)
    return codes


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Lowercase technical tokenizer. Keeps E05, HM-5000, over-current intact."""
    tokens: list[str] = []
    for token in _TOKEN_RE.findall((text or "").lower()):
        if len(token) < 2 and not token.isdigit():
            continue
        if not keep_stopwords and token in _STOPWORDS:
            continue
        tokens.append(token)
        if "-" in token or "_" in token or "/" in token:
            tokens.extend(p for p in re.split(r"[-_/]", token) if len(p) >= 2)
    return tokens


def expand_query_for_keyword(query: str) -> list[str]:
    """Tokens plus normalised forms of error codes found in the query."""
    tokens = tokenize(query)
    for code in extract_error_codes(query):
        low = code.lower()
        for variant in (low, low.replace("-", ""), low.replace("-", "-")):
            if variant and variant not in tokens:
                tokens.append(variant)
    return tokens or tokenize(query, keep_stopwords=True)


# ----------------------------------------------------------------------
# Retrieved chunk
# ----------------------------------------------------------------------
@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    semantic_score: float | None = None
    bm25_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    rank: int = 0

    # Convenient metadata accessors -------------------------------------
    @property
    def filename(self) -> str:
        return str(self.metadata.get("filename", "Unknown document"))

    @property
    def title(self) -> str:
        return str(self.metadata.get("title") or self.filename)

    @property
    def page(self) -> int:
        try:
            return int(self.metadata.get("page", 0) or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def model(self) -> str:
        return str(self.metadata.get("model", "Unknown"))

    @property
    def manufacturer(self) -> str:
        return str(self.metadata.get("manufacturer", "Unknown"))

    @property
    def section(self) -> str:
        return str(self.metadata.get("section", "General"))

    @property
    def doc_type(self) -> str:
        return str(self.metadata.get("doc_type", "manual"))

    @property
    def document_hash(self) -> str:
        return str(self.metadata.get("document_hash", ""))

    @property
    def source_label(self) -> str:
        model = self.model if self.model and self.model != "Unknown" else self.manufacturer
        return f"{self.filename} (p. {self.page}) - {model}"

    def citation(self) -> dict[str, Any]:
        """The citation shape used by the UI, reports and validators."""
        return {
            "document": self.filename,
            "title": self.title,
            "page": self.page,
            "model": self.model,
            "manufacturer": self.manufacturer,
            "section": self.section,
            "document_hash": self.document_hash,
            "chunk_id": self.chunk_id,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": dict(self.metadata),
            "semantic_score": self.semantic_score,
            "bm25_score": self.bm25_score,
            "fusion_score": self.fusion_score,
            "rerank_score": self.rerank_score,
            "rank": self.rank,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetrievedChunk":
        return cls(
            chunk_id=data.get("chunk_id", ""),
            text=data.get("text", ""),
            metadata=dict(data.get("metadata") or {}),
            semantic_score=data.get("semantic_score"),
            bm25_score=data.get("bm25_score"),
            fusion_score=data.get("fusion_score"),
            rerank_score=data.get("rerank_score"),
            rank=int(data.get("rank", 0) or 0),
        )


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    sufficient: bool = False
    reason: str = ""
    used_reranker: bool = False
    candidates_considered: int = 0
    notes: list[str] = field(default_factory=list)

    def top_score(self) -> float | None:
        return self.chunks[0].rerank_score if self.chunks else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "chunks": [c.to_dict() for c in self.chunks],
            "sufficient": self.sufficient,
            "reason": self.reason,
            "used_reranker": self.used_reranker,
            "candidates_considered": self.candidates_considered,
            "notes": list(self.notes),
        }


# ----------------------------------------------------------------------
# Filters and BM25 index
# ----------------------------------------------------------------------
def matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key in ("manufacturer", "model", "doc_type", "document_hash", "filename"):
        value = filters.get(key)
        if value not in (None, "", "All") and metadata.get(key) != value:
            return False
    return True


class BM25Index:
    """In-memory BM25 index over all chunks. Rebuilt only when the corpus changes."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.records: list[dict[str, Any]] = list(records)
        self._tokenized: list[list[str]] = []
        for rec in self.records:
            meta = rec.get("metadata") or {}
            haystack = " ".join(
                str(x)
                for x in (
                    meta.get("filename", ""),
                    meta.get("manufacturer", ""),
                    meta.get("model", ""),
                    meta.get("section", ""),
                    rec.get("text", ""),
                )
            )
            self._tokenized.append(tokenize(haystack) or ["_"])
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def search(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return records with positive BM25 score, best first."""
        if self._bm25 is None or not self.records:
            return []
        tokens = expand_query_for_keyword(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        scored: list[tuple[float, int]] = []
        for i, rec in enumerate(self.records):
            if not matches_filters(rec.get("metadata") or {}, filters):
                continue
            s = float(scores[i])
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [
            {"record": self.records[i], "score": s, "rank": rank}
            for rank, (s, i) in enumerate(scored[: max(1, top_k)])
        ]


# ----------------------------------------------------------------------
# Reciprocal Rank Fusion
# ----------------------------------------------------------------------
def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[dict[str, Any]]],
    *,
    k: int = 60,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Fuse ranked result lists using RRF: sum(1 / (k + rank)).

    Raw scores from different retrievers are never mixed. Each ranked list has
    records as {"id", "text", "metadata", ...} (1-based rank = list position).
    """
    fused: dict[str, dict[str, Any]] = {}
    for results in ranked_lists:
        for position, item in enumerate(results, start=1):
            cid = item["id"]
            entry = fused.setdefault(
                cid,
                {
                    "id": cid,
                    "text": item.get("text", ""),
                    "metadata": dict(item.get("metadata") or {}),
                    "fusion_score": 0.0,
                    "semantic_score": None,
                    "bm25_score": None,
                },
            )
            entry["fusion_score"] += 1.0 / (k + position)
            if item.get("semantic_score") is not None:
                entry["semantic_score"] = float(item["semantic_score"])
            if item.get("bm25_score") is not None:
                entry["bm25_score"] = float(item["bm25_score"])
            if not entry["text"] and item.get("text"):
                entry["text"] = item["text"]
    ordered = sorted(fused.values(), key=lambda x: (-x["fusion_score"], x["id"]))
    return ordered[: max(1, top_n)]


def format_context(
    chunks: Sequence[RetrievedChunk],
    *,
    max_chars: int = 9000,
    max_tokens: int | None = None,
) -> tuple[str, list[RetrievedChunk]]:
    """Build a numbered evidence block [S1]..[Sn] for the LLM.

    Only chunks that fit in the context budget are included. Returns the text
    and the list of chunks actually included (their indexes map to [S#]).
    """
    parts: list[str] = []
    included: list[RetrievedChunk] = []
    used = 0
    token_budget = max_tokens * 4 if max_tokens else None
    for chunk in chunks:
        header = (
            f"[S{len(included) + 1}] Document: {chunk.filename} | Page: {chunk.page} | "
            f"Manufacturer: {chunk.manufacturer} | Model: {chunk.model} | "
            f"Section: {chunk.section}\n"
        )
        body = chunk.text.strip()
        block = f"{header}{body}\n"
        block_len = len(block)
        if included and (used + block_len > max_chars or (token_budget and used + block_len > token_budget)):
            continue
        if not included and (used + block_len > max_chars or (token_budget and used + block_len > token_budget)):
            # Always keep one truncated chunk if the budget is tiny.
            allowed = max(200, min(max_chars, token_budget or max_chars))
            parts.append(block[:allowed] + "\n[truncated]\n")
            included.append(chunk)
            break
        parts.append(block)
        included.append(chunk)
        used += block_len
    return "\n".join(parts), included


def context_tokens(chunks: Iterable[RetrievedChunk]) -> int:
    return sum(estimate_tokens(c.text) for c in chunks)
