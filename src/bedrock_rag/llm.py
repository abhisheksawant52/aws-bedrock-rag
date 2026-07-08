"""Text generation backed by Anthropic Claude models on Amazon Bedrock."""

from __future__ import annotations

import json
from typing import Any

from .config import Settings
from .logging_config import get_logger

logger = get_logger(__name__)

_MAX_TOKENS = 1024


class BedrockLLM:
    """Wraps a Claude model exposed via `bedrock-runtime`.

    The `boto3` client is created lazily on first use so importing this module,
    or constructing this class, never triggers a network call or requires
    valid AWS credentials.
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

    def generate(self, prompt: str, max_tokens: int = _MAX_TOKENS) -> str:
        """Return a completion for `prompt` using the configured Claude model.

        Falls back to a clearly-labelled stub response if Bedrock cannot be
        reached, so the surrounding service remains usable in development.
        """
        try:
            client = self._get_client()
            body = json.dumps(
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                }
            )
            response = client.invoke_model(
                modelId=self._settings.bedrock_model_id,
                body=body,
                accept="application/json",
                contentType="application/json",
            )
            payload = json.loads(response["body"].read())
            content = payload.get("content")
            if isinstance(content, list) and content:
                return str(content[0].get("text", "")).strip()
        except Exception:  # noqa: BLE001 - degrade gracefully in dev/test
            logger.warning("Falling back to stub completion", exc_info=True)

        return self._stub_completion(prompt)

    @staticmethod
    def _stub_completion(prompt: str) -> str:
        """Deterministic placeholder response used when Bedrock is unavailable."""
        snippet = prompt.strip().splitlines()[0][:120] if prompt.strip() else ""
        return f"[stub answer] Unable to reach Bedrock; echoing prompt: {snippet}"
