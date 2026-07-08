"""Vector similarity retrieval over a pgvector-backed PostgreSQL table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Settings
from .embeddings import BedrockEmbeddings
from .logging_config import get_logger

logger = get_logger(__name__)

_TABLE_NAME = "document_chunks"


@dataclass
class RetrievedChunk:
    """A single chunk of retrieved context."""

    content: str
    source: str
    score: float


class PgVectorRetriever:
    """Performs cosine-similarity search against a `pgvector` table.

    The `psycopg` connection is opened lazily so importing this module or
    constructing this class never requires a reachable database.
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

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return the `top_k` most similar chunks to `query`.

        Falls back to an empty result set if the database cannot be reached,
        allowing the calling service to degrade gracefully rather than crash.
        """
        k = top_k or self._settings.top_k
        query_vector = self._embeddings.embed_text(query)

        try:
            connection = self._get_connection()
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    SELECT content, source, 1 - (embedding <=> %s) AS score
                    FROM {_TABLE_NAME}
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (query_vector, query_vector, k),
                )
                rows = cursor.fetchall()
            return [
                RetrievedChunk(content=row[0], source=row[1], score=float(row[2]))
                for row in rows
            ]
        except Exception:  # noqa: BLE001 - degrade gracefully in dev/test
            logger.warning("PgVector retrieval unavailable, returning no chunks", exc_info=True)
            return []
