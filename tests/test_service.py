"""Unit tests for domain modules that require no network access."""

from bedrock_rag.config import Settings
from bedrock_rag.ingestion import chunk_text
from bedrock_rag.service import RagService


def test_chunk_text_splits_long_text() -> None:
    text = "a" * 1000
    chunks = chunk_text(text, source="doc.txt", chunk_size=400, chunk_overlap=50)

    assert len(chunks) > 1
    assert all(chunk.source == "doc.txt" for chunk in chunks)
    assert all(len(chunk.content) <= 400 for chunk in chunks)


def test_chunk_text_empty_input_returns_no_chunks() -> None:
    assert chunk_text("   ", source="doc.txt") == []


def test_rag_service_is_ready_reflects_config() -> None:
    settings = Settings(
        pgvector_dsn="postgresql://postgres:postgres@localhost:5432/rag",
        bedrock_model_id="anthropic.claude-3-5-sonnet-20240620-v1:0",
        bedrock_embed_model_id="amazon.titan-embed-text-v2:0",
    )
    service = RagService(settings)

    assert service.is_ready() is True
