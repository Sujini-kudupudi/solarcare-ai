"""Incremental ingestion pipeline: PDF -> chunks -> local embeddings -> ChromaDB.

No LLM call is made during ingestion. Duplicate PDFs are detected by SHA-256.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .chunking import Chunk, chunk_document
from .config import AppConfig, get_config
from .document_processor import (
    CorruptPDFError,
    EmptyPDFError,
    PDFProcessingError,
    ProcessedDocument,
    ScannedPDFError,
    process_pdf_bytes,
    process_pdf_file,
)
from .embeddings import Embedder, EmbeddingError, get_embedder
from .utils import get_logger, read_json, safe_filename, sha256_file, utc_now_iso, write_json
from .vector_store import VectorStore, VectorStoreError

logger = get_logger("ingestion")


@dataclass
class IngestionResult:
    filename: str
    status: str  # ingested | updated | duplicate | needs_ocr | failed
    message: str
    document_hash: str = ""
    chunks: int = 0
    manufacturer: str = ""
    model: str = ""
    doc_type: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in {"ingested", "updated"}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IngestionService:
    """Coordinate parsing, deduplication, embedding and registry updates."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder | None = None,
        config: AppConfig | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.config = config or get_config()
        self.config.ensure_dirs()
        self.vector_store = vector_store
        self.embedder = embedder or get_embedder(self.config.embedding_model)
        self.on_change = on_change
        self._lock = threading.RLock()
        self._registry: dict[str, Any] = read_json(self.config.registry_path, {"documents": {}}) or {
            "documents": {}
        }
        self._registry.setdefault("documents", {})

    # ------------------------------------------------------------------
    # Registry helpers
    # ------------------------------------------------------------------
    @property
    def registry(self) -> dict[str, Any]:
        return self._registry

    def _save_registry(self) -> None:
        write_json(self.config.registry_path, self._registry)

    def _notify_change(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception as exc:  # noqa: BLE001
                logger.warning("on_change callback failed: %s", exc)

    def list_documents(self) -> list[dict[str, Any]]:
        """Documents recorded in the registry, with live vector counts."""
        docs: list[dict[str, Any]] = []
        for entry in self._registry["documents"].values():
            item = dict(entry)
            try:
                live_chunks = self.vector_store.document_chunk_count(item["document_hash"])
            except VectorStoreError:
                live_chunks = -1
            item["vector_chunks"] = live_chunks
            if live_chunks == 0 and int(item.get("chunks", 0)) > 0:
                item["status"] = "vectors_missing"
            docs.append(item)
        return sorted(docs, key=lambda d: str(d.get("ingested_at", "")), reverse=True)

    def get_stats(self) -> dict[str, Any]:
        docs = list(self._registry["documents"].values())
        models = sorted({str(d.get("model")) for d in docs if d.get("model") not in (None, "", "Unknown")})
        manufacturers = sorted(
            {str(d.get("manufacturer")) for d in docs if d.get("manufacturer") not in (None, "", "Unknown")}
        )
        try:
            chunk_count = self.vector_store.count()
        except VectorStoreError:
            chunk_count = 0
        by_type: dict[str, int] = {}
        for d in docs:
            key = str(d.get("doc_type", "manual"))
            by_type[key] = by_type.get(key, 0) + 1
        return {
            "documents": len(docs),
            "models": len(models),
            "model_names": models,
            "manufacturers": len(manufacturers),
            "manufacturer_names": manufacturers,
            "chunks": chunk_count,
            "by_type": by_type,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _existing_result(self, digest: str, filename: str) -> IngestionResult | None:
        existing = self._registry["documents"].get(digest)
        if not existing:
            return None
        try:
            live = self.vector_store.document_chunk_count(digest)
        except VectorStoreError:
            live = 0
        if live <= 0:
            return None  # vectors were removed: re-index
        return IngestionResult(
            filename=filename,
            status="duplicate",
            message="This exact PDF is already indexed. No embeddings were regenerated.",
            document_hash=digest,
            chunks=int(existing.get("chunks", live)),
            manufacturer=str(existing.get("manufacturer", "")),
            model=str(existing.get("model", "")),
            doc_type=str(existing.get("doc_type", "")),
        )

    def _find_by_filename(self, filename: str) -> dict[str, Any] | None:
        for entry in self._registry["documents"].values():
            if entry.get("filename") == filename:
                return entry
        return None

    def _remove_entry(self, entry: dict[str, Any]) -> None:
        old_hash = str(entry.get("document_hash", ""))
        if old_hash:
            try:
                self.vector_store.delete_document(old_hash)
            except VectorStoreError as exc:
                logger.warning("Could not remove old vectors for %s: %s", old_hash, exc)
            self._registry["documents"].pop(old_hash, None)

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------
    def ingest_pdf_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        manufacturer: str | None = None,
        model: str | None = None,
        doc_type: str | None = None,
        source_path: str = "",
    ) -> IngestionResult:
        """Process one PDF from bytes. Errors are returned, not raised."""
        display_name = safe_filename(filename)
        try:
            doc = process_pdf_bytes(
                data,
                display_name,
                manufacturer=manufacturer,
                model=model,
                doc_type=doc_type,
                source_path=source_path,
            )
            return self._ingest_processed(doc)
        except ScannedPDFError as exc:
            logger.warning("Scanned PDF needs OCR: %s", display_name)
            return IngestionResult(display_name, "needs_ocr", str(exc))
        except (EmptyPDFError, CorruptPDFError, PDFProcessingError) as exc:
            logger.warning("PDF failed: %s: %s", display_name, exc)
            return IngestionResult(display_name, "failed", str(exc))
        except Exception as exc:  # noqa: BLE001 - never crash a batch for one file
            logger.exception("Unexpected ingestion error for %s", display_name)
            return IngestionResult(display_name, "failed", f"Unexpected error: {exc}")

    def ingest_file(
        self,
        path: str | Path,
        *,
        manufacturer: str | None = None,
        model: str | None = None,
        doc_type: str | None = None,
    ) -> IngestionResult:
        """Ingest one PDF file. Duplicate files are skipped before PDF parsing."""
        p = Path(path)
        display_name = safe_filename(p.name)
        if not p.exists():
            return IngestionResult(display_name, "failed", f"File not found: {p}")
        if p.stat().st_size == 0:
            return IngestionResult(display_name, "failed", "The file is empty (0 bytes).")
        if p.stat().st_size > 80 * 1024 * 1024:
            return IngestionResult(display_name, "failed", "File is larger than the 80 MB limit.")
        try:
            digest = sha256_file(p)
        except OSError as exc:
            return IngestionResult(display_name, "failed", f"Could not read file: {exc}")

        with self._lock:
            duplicate = self._existing_result(digest, display_name)
            if duplicate:
                return duplicate

        try:
            doc = process_pdf_file(p, manufacturer=manufacturer, model=model, doc_type=doc_type)
        except ScannedPDFError as exc:
            return IngestionResult(display_name, "needs_ocr", str(exc))
        except PDFProcessingError as exc:
            return IngestionResult(display_name, "failed", str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected ingestion error for %s", display_name)
            return IngestionResult(display_name, "failed", f"Unexpected error: {exc}")

        return self._ingest_processed(doc)

    def _ingest_processed(self, doc: ProcessedDocument) -> IngestionResult:
        digest = doc.document_hash
        with self._lock:
            duplicate = self._existing_result(digest, doc.filename)
            if duplicate:
                return duplicate

            updated = False
            old_same_name = self._find_by_filename(doc.filename)
            if old_same_name is not None and old_same_name.get("document_hash") != digest:
                self._remove_entry(old_same_name)
                updated = True

            chunks: list[Chunk] = chunk_document(
                doc, chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap
            )
            if not chunks:
                return IngestionResult(
                    doc.filename, "failed", "No usable text chunks were produced.", document_hash=digest
                )

            try:
                embeddings = self.embedder.embed_documents([c.text for c in chunks])
                self.vector_store.add_chunks(chunks, embeddings)
            except (EmbeddingError, VectorStoreError) as exc:
                logger.warning("Indexing failed for %s: %s", doc.filename, exc)
                return IngestionResult(
                    doc.filename,
                    "failed",
                    f"Could not index the document: {exc}",
                    document_hash=digest,
                    manufacturer=doc.manufacturer,
                    model=doc.model,
                )

            now = utc_now_iso()
            entry = {
                **doc.to_metadata(),
                "document_hash": digest,
                "chunks": len(chunks),
                "status": "indexed",
                "warnings": list(doc.warnings),
                "ingested_at": str((old_same_name or {}).get("ingested_at") or now),
                "updated_at": now,
            }
            self._registry["documents"][digest] = entry
            self._save_registry()
            self._notify_change()
            logger.info(
                "Indexed %s (%s chunks, model=%s, manufacturer=%s)",
                doc.filename, len(chunks), doc.model, doc.manufacturer,
            )
            message = f"{'Updated' if updated else 'Indexed'} {len(chunks)} chunks from {doc.filename}."
            if doc.warnings:
                message += " Note: " + " ".join(doc.warnings)
            return IngestionResult(
                filename=doc.filename,
                status="updated" if updated else "ingested",
                message=message,
                document_hash=digest,
                chunks=len(chunks),
                manufacturer=doc.manufacturer,
                model=doc.model,
                doc_type=doc.doc_type,
                warnings=list(doc.warnings),
            )

    # ------------------------------------------------------------------
    def ingest_directory(
        self,
        directory: str | Path | None = None,
        *,
        recursive: bool = False,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> list[IngestionResult]:
        """Ingest every PDF in a directory. One bad file does not stop the batch."""
        root = Path(directory) if directory else self.config.raw_dir
        root.mkdir(parents=True, exist_ok=True)
        files = sorted(root.rglob("*.pdf") if recursive else root.glob("*.pdf"))
        results: list[IngestionResult] = []
        for i, path in enumerate(files, start=1):
            if progress_cb:
                progress_cb(i, len(files), path.name)
            results.append(self.ingest_file(path))
        return results

    def delete_document(self, document_hash: str, *, delete_raw_file: bool = True) -> tuple[bool, str]:
        """Delete a document's vectors and registry entry, and optionally its raw PDF."""
        with self._lock:
            entry = self._registry["documents"].get(document_hash)
            if entry is None:
                return False, "Document not found in the registry."
            try:
                removed = self.vector_store.delete_document(document_hash)
            except VectorStoreError as exc:
                return False, f"Could not delete vectors: {exc}"
            self._registry["documents"].pop(document_hash, None)
            self._save_registry()
            if delete_raw_file:
                src = entry.get("source_path")
                if src:
                    p = Path(src).resolve()
                    try:
                        raw_root = self.config.raw_dir.resolve()
                        if p.exists() and raw_root in p.parents:
                            p.unlink()
                    except OSError as exc:
                        logger.warning("Could not delete raw file %s: %s", p, exc)
            self._notify_change()
            return True, f"Deleted {entry.get('filename')} and {removed} indexed chunk(s)."
