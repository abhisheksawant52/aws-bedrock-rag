"""Orchestrates retrieval-augmented generation: retrieve, prompt, generate."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .embeddings import BedrockEmbeddings
from .llm import BedrockLLM
from .logging_config import get_logger
from .retriever import PgVectorRetriever

logger = get_logger(__name__)

_PROMPT_TEMPLATE = """Answer the question using only the context below. \
If the context does not contain the answer, say so.

Context:
{context}

Question: {question}

Answer:"""


@dataclass
class RagAnswer:
    """The result of answering a question via retrieval-augmented generation."""

    answer: str
    sources: list[str]


class RagService:
    """Wires together the retriever and the LLM to answer questions."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        embeddings = BedrockEmbeddings(settings)
        self._retriever = PgVectorRetriever(settings, embeddings)
        self._llm = BedrockLLM(settings)

    def is_ready(self) -> bool:
        """Return whether the service has enough configuration to operate.

        This does not perform any network calls; it only checks that the
        required configuration values are present.
        """
        return bool(
            self._settings.pgvector_dsn
            and self._settings.bedrock_model_id
            and self._settings.bedrock_embed_model_id
        )

    def answer(self, question: str, top_k: int | None = None) -> RagAnswer:
        """Answer `question` by retrieving context and generating a response."""
        k = top_k or self._settings.top_k
        chunks = self._retriever.retrieve(question, top_k=k)

        if chunks:
            context = "\n\n".join(chunk.content for chunk in chunks)
            sources = [chunk.source for chunk in chunks]
        else:
            context = "No relevant context was found."
            sources = []

        prompt = _PROMPT_TEMPLATE.format(context=context, question=question)
        answer_text = self._llm.generate(prompt)

        logger.info("Answered question with %d source(s)", len(sources))
        return RagAnswer(answer=answer_text, sources=sources)
