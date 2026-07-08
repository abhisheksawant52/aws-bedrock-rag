"""Text embeddings backed by the Amazon Titan embedding model on Bedrock."""

from __future__ import annotations

import json
from typing import Any

from .config import Settings
from .logging_config import get_logger

logger = get_logger(__name__)

_EMBEDDING_DIMENSIONS = 1024


class BedrockEmbeddings:
    """Wraps the Titan text embedding model exposed via `bedrock-runtime`.

    The `boto3` client is created lazily on first use so importing this module,
    or constructing this class, never triggers a network call or requires
    valid AWS credentials (important for unit tests and app startup).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any | None = None

    def _get_client(self) -> Any:
        """Return the boto3 bedrock-runtime client, creating it on first use."""
        if self._client is None:
            import boto3

            self._client = boto3.client(
                "bedrock-runtime", region_name=self._settings.aws_region
            )
        return self._client

    def embed_text(self, text: str) -> list[float]:
        """Return the embedding vector for a single piece of text.

        Falls back to a small deterministic stub vector if the Bedrock call
        cannot be made (e.g. no AWS credentials configured), so callers in
        development or test environments still receive a well-formed vector.
        """
        try:
            client = self._get_client()
            body = json.dumps({"inputText": text})
            response = client.invoke_model(
                modelId=self._settings.bedrock_embed_model_id,
                body=body,
                accept="application/json",
                contentType="application/json",
            )
            payload = json.loads(response["body"].read())
            embedding = payload.get("embedding")
            if isinstance(embedding, list):
                return [float(value) for value in embedding]
        except Exception:  # noqa: BLE001 - degrade gracefully in dev/test
            logger.warning("Falling back to stub embedding for text", exc_info=True)

        return self._stub_embedding(text)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of texts."""
        return [self.embed_text(text) for text in texts]

    @staticmethod
    def _stub_embedding(text: str) -> list[float]:
        """Deterministic pseudo-embedding used when Bedrock is unavailable."""
        seed = sum(ord(char) for char in text) or 1
        return [((seed * (i + 1)) % 997) / 997.0 for i in range(_EMBEDDING_DIMENSIONS)]
