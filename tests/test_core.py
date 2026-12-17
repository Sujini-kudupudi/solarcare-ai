"""Core smoke tests for SolarCare AI."""

from pathlib import Path

import pytest

from src.chunking import chunk_document
from src.config import AppConfig
from src.document_processor import process_pdf_bytes
from src.ingestion import IngestionService
from src.llm import answer_from_chunks
from src.reporting import build_report_pdf
from src.retrieval import RetrievedChunk, format_context, reciprocal_rank_fusion
from src.utils import safe_filename
from src.vector_store import VectorStore
from src.embeddings import get_embedder
from src.hybrid_search import HybridRetriever
from src.reranker import get_reranker


SAMPLE_PDF = Path(__file__).resolve().parents[1] / "test_manual.pdf"


@pytest.fixture()
def temp_config(tmp_path: Path) -> AppConfig:
    config = AppConfig(
        gemini_api_key="",
        chroma_path=tmp_path / "chroma",
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        evaluation_dir=tmp_path / "evaluation",
    )
    config.ensure_dirs()
    return config


def test_safe_filename_and_chunk_validation():
    assert safe_filename("../evil.exe").endswith(".pdf")
    with pytest.raises(ValueError):
        chunk_document(
            process_pdf_bytes(SAMPLE_PDF.read_bytes(), "sample.pdf"),
            chunk_size=50,
        )


def test_pdf_processing_and_chunking():
    doc = process_pdf_bytes(SAMPLE_PDF.read_bytes(), "sample.pdf")
    assert doc.page_count == 1
    assert doc.model == "HelioMax HM-5000"
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)
    assert chunks
    assert all(c.metadata["page"] == 1 for c in chunks)


def test_ingestion_duplicate_delete_and_persistence(temp_config: AppConfig):
    store = VectorStore(temp_config.chroma_path)
    embedder = get_embedder(temp_config.embedding_model)
    service = IngestionService(store, embedder, temp_config)

    result = service.ingest_file(SAMPLE_PDF)
    assert result.status == "ingested"
    assert result.chunks >= 1
    assert service.get_stats()["documents"] == 1

    duplicate = service.ingest_file(SAMPLE_PDF)
    assert duplicate.status == "duplicate"

    # A new service reads the same persisted store after restart.
    restarted = IngestionService(VectorStore(temp_config.chroma_path), embedder, temp_config)
    assert restarted.get_stats()["chunks"] == service.get_stats()["chunks"]

    ok, _ = service.delete_document(service.list_documents()[0]["document_hash"])
    assert ok
    assert service.get_stats()["documents"] == 0


def test_hybrid_retrieval_and_reranking(temp_config: AppConfig):
    store = VectorStore(temp_config.chroma_path)
    embedder = get_embedder(temp_config.embedding_model)
    service = IngestionService(store, embedder, temp_config)
    service.ingest_file(SAMPLE_PDF)

    reranker = get_reranker(temp_config.reranker_model) if temp_config.enable_reranker else None
    retriever = HybridRetriever(store, embedder, reranker, temp_config)
    result = retriever.retrieve("What does error code E05 mean?", top_k=3)

    assert result.chunks
    assert result.sufficient is True
    assert result.used_reranker is True
    assert result.chunks[0].page == 1

    service.delete_document(service.list_documents()[0]["document_hash"])


def test_llm_requires_key_and_report_generation(temp_config: AppConfig):
    store = VectorStore(temp_config.chroma_path)
    embedder = get_embedder(temp_config.embedding_model)
    service = IngestionService(store, embedder, temp_config)
    service.ingest_file(SAMPLE_PDF)
    docs = service.list_documents()

    answer = answer_from_chunks(temp_config, "What does E05 mean?", [])
    assert answer.error == "No evidence was available for this question."

    no_key_answer = answer_from_chunks(
        temp_config,
        "What does E05 mean?",
        [
            RetrievedChunk(
                chunk_id="x",
                text="E05: Over temperature condition",
                metadata={"filename": "sample.pdf", "page": 1, "manufacturer": "Test", "model": "HM-5000", "section": "Errors"},
            )
        ],
        sufficient=True,
    )
    assert no_key_answer.error == "GEMINI_API_KEY is not configured."

    pdf = build_report_pdf(
        title="Test Report",
        config=temp_config,
        stats=service.get_stats(),
        documents=docs,
    )
    assert pdf.startswith(b"%PDF")

    included_text, included = format_context(
        [
            RetrievedChunk(
                chunk_id="x",
                text="E05: Over temperature condition",
                metadata={"filename": "sample.pdf", "page": 1, "manufacturer": "Test", "model": "HM-5000", "section": "Errors"},
            )
        ],
        max_chars=100,
    )
    assert "[S1]" in included_text
    assert len(included) == 1

    fused = reciprocal_rank_fusion(
        [[{"id": "a", "text": "x", "metadata": {}, "semantic_score": 0.9}]],
        k=60,
        top_n=1,
    )
    assert fused and fused[0]["id"] == "a"

    service.delete_document(service.list_documents()[0]["document_hash"])


def test_config_override():
    config = AppConfig(gemini_api_key="secret")
    overridden = config.with_overrides(gemini_api_key=None, retrieval_top_k=3)
    assert overridden.gemini_api_key == "secret"
    assert overridden.retrieval_top_k == 3
