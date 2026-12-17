"""Hybrid retrieval: semantic + BM25 -> RRF -> cross-encoder rerank -> evidence check."""

from __future__ import annotations

import threading
from typing import Any

from .config import AppConfig, get_config
from .embeddings import Embedder, EmbeddingError
from .reranker import Reranker, RerankerError
from .retrieval import (
    BM25Index,
    RetrievedChunk,
    RetrievalResult,
    extract_error_codes,
    preprocess_query,
    reciprocal_rank_fusion,
    tokenize,
)
from .utils import get_logger
from .vector_store import VectorStore, VectorStoreError, build_where

logger = get_logger("hybrid_search")


class HybridRetriever:
    """Combine local semantic search, BM25 keyword search, RRF and reranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        config: AppConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.config = config or get_config()
        self._bm25_lock = threading.Lock()
        self._bm25_signature: str | None = None
        self._bm25_index: BM25Index | None = None

    # ------------------------------------------------------------------
    def invalidate_bm25(self) -> None:
        with self._bm25_lock:
            self._bm25_signature = None
            self._bm25_index = None

    def _get_bm25(self) -> BM25Index:
        """Return the cached BM25 index, rebuilding it only if the corpus changed."""
        signature = self.vector_store.corpus_signature()
        with self._bm25_lock:
            if self._bm25_index is None or self._bm25_signature != signature:
                records = self.vector_store.get_all_chunks()
                self._bm25_index = BM25Index(records)
                self._bm25_signature = signature
                logger.info("BM25 index built for %s chunks", len(records))
            return self._bm25_index

    # ------------------------------------------------------------------
    def semantic_search(
        self, query: str, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        where = build_where(filters)
        try:
            embedding = self.embedder.embed_query(query)
        except EmbeddingError:
            raise
        records = self.vector_store.semantic_search(embedding, top_k=top_k, where=where)
        return [
            {
                "id": rec["id"],
                "text": rec["text"],
                "metadata": rec["metadata"],
                "semantic_score": rec["semantic_score"],
                "bm25_score": None,
                "rank": rank,
            }
            for rank, rec in enumerate(records, start=1)
        ]

    def keyword_search(
        self, query: str, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        index = self._get_bm25()
        hits = index.search(query, top_k=top_k, filters=filters)
        return [
            {
                "id": hit["record"]["id"],
                "text": hit["record"]["text"],
                "metadata": hit["record"]["metadata"],
                "semantic_score": None,
                "bm25_score": hit["score"],
                "rank": hit["rank"] + 1,
            }
            for hit in hits
        ]

    # ------------------------------------------------------------------
    def _validate_evidence(self, query: str, ranked: list[RetrievedChunk]) -> tuple[bool, str]:
        """Decide whether retrieved evidence is strong enough to answer."""
        if not ranked:
            return False, "no_evidence"
        top = ranked[0]
        cfg = self.config

        # 1. Cross-encoder score is the strongest signal when available.
        if top.rerank_score is not None and top.rerank_score >= cfg.min_rerank_score:
            return True, "rerank_score"

        # 2. Exact error-code match in the top passage (critical for diagnosis).
        codes = extract_error_codes(query)
        if codes:
            haystack = "".join(ch for ch in f"{top.metadata.get('section', '')} {top.text}".lower() if ch.isalnum())
            if any("".join(ch for ch in code.lower() if ch.isalnum()) in haystack for code in codes):
                return True, "exact_error_code"

        # 3. Strong semantic similarity to the query.
        if top.semantic_score is not None and top.semantic_score >= cfg.min_semantic_score:
            return True, "semantic_score"

        # 4. Strong keyword match with reasonable term coverage.
        q_tokens = set(tokenize(query))
        if top.bm25_score is not None and q_tokens:
            d_tokens = set(tokenize(f"{top.metadata.get('section', '')} {top.text}"))
            coverage = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            if top.bm25_score >= 2.0 and coverage >= 0.5:
                return True, "bm25_score"

        return False, "weak_evidence"

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        """Run the full retrieval workflow and validate the evidence."""
        clean_query = preprocess_query(query)
        cfg = self.config
        top_k = int(top_k or cfg.retrieval_top_k)
        if not clean_query:
            return RetrievalResult(query="", sufficient=False, reason="empty_query")
        if self.vector_store.count() == 0:
            return RetrievalResult(
                query=clean_query, sufficient=False, reason="empty_index", notes=["No indexed documents."]
            )

        notes: list[str] = []
        cand_k = max(cfg.rerank_candidates, top_k * 2)
        sem_k = max(cfg.semantic_candidates, cand_k)

        semantic_hits: list[dict[str, Any]] = []
        try:
            semantic_hits = self.semantic_search(clean_query, top_k=sem_k, filters=filters)
        except (VectorStoreError, EmbeddingError) as exc:
            notes.append(f"Semantic search unavailable: {exc}")
            logger.warning("Semantic search failed: %s", exc)

        keyword_hits: list[dict[str, Any]] = []
        try:
            keyword_hits = self.keyword_search(clean_query, top_k=max(cfg.bm25_candidates, cand_k), filters=filters)
        except (VectorStoreError, Exception) as exc:  # noqa: BLE001
            notes.append(f"Keyword search unavailable: {exc}")
            logger.warning("Keyword search failed: %s", exc)

        if not semantic_hits and not keyword_hits:
            return RetrievalResult(
                query=clean_query,
                sufficient=False,
                reason="no_candidates",
                notes=notes,
                candidates_considered=0,
            )

        fused = reciprocal_rank_fusion(
            [semantic_hits, keyword_hits], k=cfg.rrf_k, top_n=max(cfg.rerank_candidates, top_k)
        )
        candidates = [
            RetrievedChunk(
                chunk_id=item["id"],
                text=item["text"],
                metadata=item["metadata"],
                semantic_score=item.get("semantic_score"),
                bm25_score=item.get("bm25_score"),
                fusion_score=item.get("fusion_score"),
            )
            for item in fused
        ]

        used_reranker = False
        ranked: list[RetrievedChunk]
        if self.reranker is not None and cfg.enable_reranker:
            try:
                reranked = self.reranker.rerank(
                    clean_query, [c.text for c in candidates], top_k=min(cfg.rerank_candidates, len(candidates))
                )
                ranked = []
                for original_index, score in reranked:
                    chunk = candidates[original_index]
                    chunk.rerank_score = float(score)
                    ranked.append(chunk)
                used_reranker = True
            except RerankerError as exc:
                notes.append(f"Reranker unavailable, using fusion order: {exc}")
                logger.warning("Reranking failed: %s", exc)
                ranked = sorted(candidates, key=lambda c: -(c.fusion_score or 0.0))
        else:
            ranked = sorted(candidates, key=lambda c: -(c.fusion_score or 0.0))

        sufficient, reason = self._validate_evidence(clean_query, ranked)
        final = ranked[:top_k]
        for i, chunk in enumerate(final, start=1):
            chunk.rank = i
        return RetrievalResult(
            query=clean_query,
            chunks=final,
            sufficient=sufficient,
            reason=reason,
            used_reranker=used_reranker,
            candidates_considered=len(candidates),
            notes=notes,
        )
