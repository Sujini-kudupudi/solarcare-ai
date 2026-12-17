"""Persistent ChromaDB vector store. Embeddings are supplied by the caller."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

from .chunking import Chunk
from .utils import get_logger

logger = get_logger("vector_store")

COLLECTION_NAME = "solarcare_chunks"


class VectorStoreError(RuntimeError):
    """ChromaDB could not be opened or queried."""


def build_where(filters: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Convert simple filters to a Chroma `where` clause (all conditions ANDed)."""
    if not filters:
        return None
    clauses: list[dict[str, Any]] = []
    for key in ("manufacturer", "model", "doc_type", "document_hash", "filename"):
        value = filters.get(key)
        if value not in (None, "", "All"):
            clauses.append({key: {"$eq": value}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class VectorStore:
    """Thin wrapper around a persistent Chroma collection."""

    def __init__(self, path: str | Path, collection_name: str = COLLECTION_NAME) -> None:
        self.path = Path(path)
        self.collection_name = collection_name
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False)
            )
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:  # noqa: BLE001 - chroma raises many error types
            raise VectorStoreError(
                f"Could not open ChromaDB at '{self.path}'. Details: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Could not count vectors: {exc}") from exc

    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int:
        """Upsert chunks and their embeddings. IDs are deterministic, so re-runs are safe."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0
        batch = 256
        try:
            for start in range(0, len(chunks), batch):
                part = chunks[start : start + batch]
                self._collection.upsert(
                    ids=[c.chunk_id for c in part],
                    documents=[c.text for c in part],
                    metadatas=[dict(c.metadata) for c in part],
                    embeddings=[list(e) for e in embeddings[start : start + batch]],
                )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Could not store chunks in ChromaDB: {exc}") from exc
        return len(chunks)

    def document_chunk_count(self, document_hash: str) -> int:
        """Number of stored chunks for one document hash."""
        try:
            res = self._collection.get(where={"document_hash": document_hash}, include=[])
            return len(res.get("ids") or [])
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Could not inspect document vectors: {exc}") from exc

    def delete_document(self, document_hash: str) -> int:
        """Remove every chunk of one document. Returns the number of chunks removed."""
        try:
            existing = self._collection.get(where={"document_hash": document_hash}, include=[])
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Could not delete document vectors: {exc}") from exc

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Return all chunks (used to build the local BM25 index)."""
        try:
            res = self._collection.get(include=["documents", "metadatas"])
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Could not read chunks from ChromaDB: {exc}") from exc
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        out: list[dict[str, Any]] = []
        for i, cid in enumerate(ids):
            out.append(
                {
                    "id": cid,
                    "text": docs[i] if i < len(docs) else "",
                    "metadata": dict(metas[i] or {}) if i < len(metas) else {},
                }
            )
        return out

    def corpus_signature(self) -> str:
        """Cheap fingerprint of the indexed corpus; changes when chunks are added or removed."""
        try:
            res = self._collection.get(include=[])
            ids = sorted(res.get("ids") or [])
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Could not read chunk IDs: {exc}") from exc
        return hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()

    def semantic_search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 8,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Cosine similarity search. Returns records sorted best-first."""
        total = self.count()
        if total == 0:
            return []
        n_results = max(1, min(int(top_k), total))
        kwargs: dict[str, Any] = {
            "query_embeddings": [list(query_embedding)],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        try:
            res = self._collection.query(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Semantic search failed: {exc}") from exc
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        records: list[dict[str, Any]] = []
        for i, cid in enumerate(ids):
            distance = float(dists[i]) if i < len(dists) else 1.0
            records.append(
                {
                    "id": cid,
                    "text": docs[i] if i < len(docs) else "",
                    "metadata": dict(metas[i] or {}) if i < len(metas) else {},
                    "distance": distance,
                    "semantic_score": 1.0 - distance,
                }
            )
        return records

    def list_documents(self) -> list[dict[str, Any]]:
        """Aggregate indexed chunks per document (derived from chunk metadata)."""
        stats: dict[str, dict[str, Any]] = {}
        for item in self.get_all_chunks():
            meta = item["metadata"]
            key = str(meta.get("document_hash", "unknown"))
            entry = stats.setdefault(
                key,
                {
                    "document_hash": key,
                    "filename": meta.get("filename", "unknown"),
                    "title": meta.get("title", ""),
                    "manufacturer": meta.get("manufacturer", "Unknown"),
                    "model": meta.get("model", "Unknown"),
                    "doc_type": meta.get("doc_type", "manual"),
                    "page_count": int(meta.get("page_count", 0) or 0),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
        return sorted(stats.values(), key=lambda d: (d["manufacturer"], d["model"], d["filename"]))

    def health_check(self) -> dict[str, Any]:
        """Basic health report for Settings and the Dashboard."""
        try:
            count = self.count()
            self._client.heartbeat()
            return {
                "ok": True,
                "collection": self.collection_name,
                "path": str(self.path),
                "chunks": count,
                "documents": len(self.list_documents()),
                "message": "ChromaDB is reachable and persistent.",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "collection": self.collection_name,
                "path": str(self.path),
                "chunks": 0,
                "documents": 0,
                "message": f"ChromaDB health check failed: {exc}",
            }
