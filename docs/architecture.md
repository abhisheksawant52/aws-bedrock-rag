# Architecture

## Overview

AWS Bedrock RAG Service is a FastAPI application that answers questions by
retrieving relevant document chunks from a `pgvector`-backed PostgreSQL table
and generating a grounded answer with Anthropic Claude on Amazon Bedrock.

## Components

- **API layer** (`bedrock_rag/main.py`): FastAPI app exposing `/health`,
  `/ready`, and `/query`.
- **Service layer** (`bedrock_rag/service.py`): `RagService` orchestrates the
  retrieve -> build prompt -> generate flow.
- **Embeddings** (`bedrock_rag/embeddings.py`): `BedrockEmbeddings` wraps the
  Amazon Titan embedding model via the `bedrock-runtime` boto3 client.
- **Retriever** (`bedrock_rag/retriever.py`): `PgVectorRetriever` performs
  cosine-similarity search over a `pgvector` table of document chunks.
- **Ingestion** (`bedrock_rag/ingestion.py`): `IngestionPipeline` chunks raw
  text, embeds each chunk with Titan, and upserts the vectors into pgvector.
- **LLM** (`bedrock_rag/llm.py`): `BedrockLLM` invokes an Anthropic Claude
  model on Bedrock to generate the final answer.

All external clients (`boto3`, `psycopg`) are constructed lazily, so
importing the application or running tests never requires live AWS or
database credentials.

## Request flow (`POST /query`)

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI API
    participant Retriever as PgVectorRetriever
    participant DB as pgvector (Postgres)
    participant LLM as BedrockLLM (Claude)

    User->>API: POST /query {question}
    API->>Retriever: retrieve(question, top_k)
    Retriever->>DB: cosine similarity search
    DB-->>Retriever: top-k chunks
    Retriever-->>API: chunks + sources
    API->>LLM: generate(prompt with context)
    LLM-->>API: answer text
    API-->>User: {answer, sources}
```

## Ingestion flow

```mermaid
flowchart LR
    Doc[Raw document] --> Chunk[chunk_text]
    Chunk --> Embed[BedrockEmbeddings - Titan]
    Embed --> Upsert[Upsert into pgvector table]
```

## Deployment topology

The service runs as a single stateless container (see `Dockerfile`) that can
be deployed to Kubernetes (see `k8s/`). It depends on:

1. A reachable PostgreSQL instance with the `pgvector` extension enabled.
2. AWS credentials with `bedrock:InvokeModel` permission for both the
   generation and embedding models.
