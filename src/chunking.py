"""Recursive character chunking with metadata preserved on every chunk."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .document_processor import ProcessedDocument, detect_heading


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"chunk_id": self.chunk_id, "text": self.text, "metadata": dict(self.metadata)}


def make_chunk_id(document_hash: str, page_number: int, index: int) -> str:
    """Deterministic ID: the same PDF page and split position always gives the same ID."""
    return f"{document_hash[:16]}-p{page_number:04d}-c{index:03d}"


def _section_for_chunk(text: str, page_section: str) -> str:
    section = page_section
    for line in text.splitlines()[:6]:
        heading = detect_heading(line)
        if heading:
            section = heading
            break
    return section


def chunk_document(
    doc: ProcessedDocument,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Split a processed document into overlapping chunks.

    Chunks never cross page boundaries, so every chunk has one real PDF page number.
    """
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )
    chunks: list[Chunk] = []
    for page in doc.pages:
        pieces = splitter.split_text(page.text)
        for idx, piece in enumerate(pieces):
            text = piece.strip()
            if len(re.sub(r"\W", "", text)) < 10:
                continue  # never index meaningless text
            chunk_id = make_chunk_id(doc.document_hash, page.page_number, idx)
            metadata = {
                "chunk_id": chunk_id,
                "document_hash": doc.document_hash,
                "filename": doc.filename,
                "title": doc.title,
                "manufacturer": doc.manufacturer,
                "model": doc.model,
                "doc_type": doc.doc_type,
                "page": int(page.page_number),
                "page_count": int(doc.page_count),
                "section": _section_for_chunk(text, page.section) or "General",
                "chunk_index": idx,
            }
            chunks.append(Chunk(chunk_id=chunk_id, text=text, metadata=metadata))
    return chunks
