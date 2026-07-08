"""Document ingestion: chunk text, embed each chunk, and upsert into pgvector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Settings
from .embeddings import BedrockEmbeddings
from .logging_config import get_logger

logger = get_logger(__name__)

_TABLE_NAME = "document_chunks"
_DEFAULT_CHUNK_SIZE = 800
_DEFAULT_CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    """A single chunk of source text ready for embedding."""

    content: str
    source: str


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split `text` into overlapping chunks suitable for embedding.

    This is a pure function with no I/O, so it is easy to unit test.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    step = chunk_size - chunk_overlap
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(content=piece, source=source))
        if end == len(text):
            break
        start += step
    return chunks


class IngestionPipeline:
    """Chunks documents, embeds them via Bedrock Titan, and upserts into pgvector.

    The database connection is created lazily so importing this module never
    requires a reachable database.
    """

    def __init__(self, settings: Settings, embeddings: BedrockEmbeddings) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._connection: Any | None = None

    def _get_connection(self) -> Any:
        """Return a psycopg connection, opening it on first use."""
        if self._connection is None:
            import psycopg

            self._connection = psycopg.connect(self._settings.pgvector_dsn)
        return self._connection

    def ingest_document(self, text: str, source: str) -> int:
        """Chunk, embed, and upsert `text` into the pgvector table.

        Returns the number of chunks written. Raises if the database is
        unreachable, since ingestion is an explicit write operation that
        should surface failures rather than silently degrade.
        """
        chunks = chunk_text(text, source)
        if not chunks:
            logger.info("No content to ingest for source=%s", source)
            return 0

        vectors = self._embeddings.embed_texts([chunk.content for chunk in chunks])

        connection = self._get_connection()
        with connection.cursor() as cursor:
            for chunk, vector in zip(chunks, vectors, strict=True):
                cursor.execute(
                    f"""
                    INSERT INTO {_TABLE_NAME} (content, source, embedding)
                    VALUES (%s, %s, %s)
                    """,
                    (chunk.content, chunk.source, vector),
                )
        connection.commit()
        logger.info("Ingested %d chunks for source=%s", len(chunks), source)
        return len(chunks)
