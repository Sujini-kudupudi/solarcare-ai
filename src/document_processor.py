"""PDF text extraction with page-level metadata.

Uses PyMuPDF locally. No LLM or network call is made here.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import normalize_whitespace, sha256_bytes, sha256_file

try:  # PyMuPDF >= 1.24 exposes both names
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

from .utils import get_logger

logger = get_logger("document_processor")


class PDFProcessingError(Exception):
    """Base class for ingestion errors that are safe to show to users."""


class CorruptPDFError(PDFProcessingError):
    """The file is not a valid, readable PDF."""


class EmptyPDFError(PDFProcessingError):
    """The PDF has no pages or no extractable content."""


class ScannedPDFError(PDFProcessingError):
    """The PDF appears to contain page images only; OCR is required."""


@dataclass
class DocumentPage:
    page_number: int  # 1-based physical PDF page number
    text: str
    section: str = ""


@dataclass
class ProcessedDocument:
    document_hash: str
    filename: str
    title: str
    manufacturer: str
    model: str
    doc_type: str
    page_count: int
    pages: list[DocumentPage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_path: str = ""

    @property
    def text_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "document_hash": self.document_hash,
            "filename": self.filename,
            "title": self.title,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "doc_type": self.doc_type,
            "page_count": self.page_count,
            "text_chars": self.text_chars,
            "source_path": self.source_path,
        }


# ----------------------------------------------------------------------
# Heading and metadata detection (local heuristics)
# ----------------------------------------------------------------------
_NUMBERED_HEADING = re.compile(r"^\s*(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z][A-Za-z0-9 &/,\-()]{2,70})\s*$")
_ALL_CAPS_HEADING = re.compile(r"^[A-Z][A-Z0-9 &/,\-()]{3,60}$")
_HEADING_WORDS = (
    "error", "fault", "troubleshoot", "maintenance", "specification", "safety",
    "installation", "overload", "protection", "warranty", "commissioning",
    "technical", "operation", "appendix", "glossary", "inspection", "diagnostic",
    "introduction", "overview", "electrical", "connection", "monitoring",
)


def looks_like_heading(line: str) -> bool:
    """True if a line looks like a section heading in a technical manual."""
    s = line.strip()
    if not (3 <= len(s) <= 80) or s.endswith((".", ":", ";", ",")):
        return False
    if _NUMBERED_HEADING.match(s):
        return True
    if _ALL_CAPS_HEADING.match(s) and any(c.isalpha() for c in s):
        return True
    low = s.lower()
    return len(s) <= 60 and any(low.startswith(w) for w in _HEADING_WORDS) and not re.search(
        r"\d{3,}", s
    )


def detect_heading(line: str) -> str:
    """Return a clean heading string, or an empty string."""
    if not looks_like_heading(line):
        return ""
    return re.sub(r"\s+", " ", line.strip())


def _infer_manufacturer_model(
    filename: str,
    first_page: str,
    manufacturer: str | None,
    model: str | None,
) -> tuple[str, str]:
    man = (manufacturer or "").strip()
    mod = (model or "").strip()

    head = first_page[:1500]
    if not man:
        m = re.search(r"(?im)^\s*Manufacturer\s*[:\-]\s*([^\n]{2,50})$", head)
        if m:
            man = m.group(1).strip()
    if not mod:
        m = re.search(r"(?im)^\s*(?:Product\s+)?Model(?:\s+Number)?\s*[:\-]\s*([A-Za-z0-9][A-Za-z0-9\-/ ]{1,30})$", head)
        if m:
            mod = m.group(1).strip()

    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    if not mod:
        # e.g. "HelioMax HM-5000 manual" -> HM-5000 (must contain a digit)
        m = re.search(r"\b([A-Za-z]{1,6}-?\d{2,5}[A-Za-z0-9]*)\b", Path(filename).stem)
        if not m:
            m = re.search(r"\b([A-Z]{1,6}-?\d{2,5}[A-Za-z0-9]*)\b", head)
        if m:
            mod = m.group(1).upper()
    if not man:
        # First token of the filename before the model, or first line of the cover page.
        first_line = next((ln.strip() for ln in first_page.splitlines() if ln.strip()), "")
        candidate = ""
        if stem:
            first_token = stem.split()[0]
            if first_token.lower() not in {
                "user", "manual", "installation", "service", "maintenance", "sample",
                "test", "demo", "example", "solar", "inverter",
            }:
                candidate = first_token
        if not candidate and first_line and len(first_line) <= 40:
            first_token = first_line.split()[0]
            if first_token.lower() not in {
                "user", "manual", "installation", "service", "maintenance", "sample",
                "test", "demo", "example", "solar", "inverter",
            }:
                candidate = first_token
        man = candidate or "Unknown"
    if not mod:
        mod = "Unknown"
    return man, mod


def _infer_doc_type(filename: str, first_page: str) -> str:
    hay = f"{filename}\n{first_page[:800]}".lower()
    if "maintenance record" in hay or "service report" in hay or "maintenance log" in hay:
        return "maintenance_record"
    if "maintenance" in hay and "manual" not in Path(filename).name.lower():
        return "maintenance_guide"
    if "datasheet" in hay or "data sheet" in hay:
        return "datasheet"
    if "quick start" in hay or "quick guide" in hay:
        return "quick_guide"
    return "manual"


# ----------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------
def process_pdf_bytes(
    data: bytes,
    filename: str,
    *,
    manufacturer: str | None = None,
    model: str | None = None,
    doc_type: str | None = None,
    source_path: str = "",
) -> ProcessedDocument:
    """Extract text page by page from PDF bytes and build metadata.

    Raises:
        EmptyPDFError: file is empty.
        CorruptPDFError: file is not a valid PDF or is encrypted.
        ScannedPDFError: no usable text layer was found; OCR is required.
    """
    if not data:
        raise EmptyPDFError("The file is empty (0 bytes).")
    if not data.lstrip()[:5].startswith(b"%PDF"):
        # Some PDFs have leading whitespace/JUNK; let PyMuPDF make the final call
        # unless the header is clearly absent.
        pass
    document_hash = sha256_bytes(data)
    try:
        doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several error types
        raise CorruptPDFError(f"Could not open PDF '{filename}': {exc}") from exc

    with doc:
        total_pages = int(doc.page_count)
        try:
            if getattr(doc, "needs_pass", False):
                raise CorruptPDFError(f"PDF '{filename}' is password-protected and cannot be indexed.")
            if total_pages == 0:
                raise EmptyPDFError(f"PDF '{filename}' has no pages.")
            meta = doc.metadata or {}
            warnings: list[str] = []
            pages: list[DocumentPage] = []
            current_section = ""
            textless_pages: list[int] = []

            for idx in range(doc.page_count):
                try:
                    page = doc.load_page(idx)
                    raw = page.get_text("text") or ""
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not read page %s of %s: %s", idx + 1, filename, exc)
                    warnings.append(f"Page {idx + 1} could not be read and was skipped.")
                    continue
                text = normalize_whitespace(raw)
                if len(re.sub(r"\W", "", text)) < 5:
                    textless_pages.append(idx + 1)
                    continue
                section_at_start = current_section
                for line in text.splitlines():
                    heading = detect_heading(line)
                    if heading:
                        current_section = heading
                if not section_at_start:
                    section_at_start = current_section
                pages.append(DocumentPage(idx + 1, text, section_at_start))
        except PDFProcessingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CorruptPDFError(f"Failed to read PDF '{filename}': {exc}") from exc

    if not pages:
        raise ScannedPDFError(
            f"'{filename}' has no extractable text layer ({total_pages} page(s) look like images). "
            "OCR is required. Run OCR (for example with ocrmypdf) and upload the searchable PDF again."
        )
    if textless_pages:
        warnings.append(
            "Pages without a text layer were skipped (OCR needed for them): "
            + ", ".join(str(p) for p in textless_pages[:20])
            + ("..." if len(textless_pages) > 20 else "")
        )

    first_text = pages[0].text
    man, mod = _infer_manufacturer_model(filename, first_text, manufacturer, model)
    detected_type = _infer_doc_type(filename, first_text)
    final_type = (doc_type or "").strip() or detected_type
    title = str(meta.get("title") or "").strip()
    if not title or title.lower() in {"untitled", "untitled document"}:
        lines = [ln.strip() for ln in first_text.splitlines() if ln.strip()]
        title = lines[0][:120] if lines else Path(filename).stem

    return ProcessedDocument(
        document_hash=document_hash,
        filename=filename,
        title=title,
        manufacturer=man,
        model=mod,
        doc_type=final_type,
        page_count=int(total_pages or len(pages)),
        pages=pages,
        warnings=warnings,
        source_path=source_path,
    )


def process_pdf_file(
    path: str | os.PathLike[str],
    *,
    manufacturer: str | None = None,
    model: str | None = None,
    doc_type: str | None = None,
) -> ProcessedDocument:
    """Read a PDF from disk and process it."""
    p = Path(path)
    if not p.exists():
        raise PDFProcessingError(f"File not found: {p}")
    if p.stat().st_size > 80 * 1024 * 1024:
        raise PDFProcessingError(f"File '{p.name}' is larger than the 80 MB limit.")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise PDFProcessingError(f"Could not read '{p.name}': {exc}") from exc
    processed = process_pdf_bytes(
        data, p.name, manufacturer=manufacturer, model=model, doc_type=doc_type, source_path=str(p)
    )
    # Guard against the file changing between the hash call and processing.
    if sha256_file(p) != processed.document_hash:
        raise PDFProcessingError(f"File '{p.name}' changed while it was being read. Try again.")
    return processed
