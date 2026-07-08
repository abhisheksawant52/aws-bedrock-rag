# AWS Bedrock RAG Service

Retrieval-augmented generation service on Amazon Bedrock (Anthropic Claude generation, Titan embeddings) with a pgvector retriever.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/abhisheksawant52/aws-bedrock-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/abhisheksawant52/aws-bedrock-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

AWS Bedrock RAG Service answers natural-language questions by retrieving the
most relevant chunks of previously ingested documents from a PostgreSQL
`pgvector` table, then asking an Anthropic Claude model on Amazon Bedrock to
generate a grounded answer from that context.

Documents are ingested by chunking raw text, embedding each chunk with the
Amazon Titan embedding model, and storing the resulting vectors alongside
their source text in `pgvector`. At query time, the same embedding model is
used to embed the incoming question, which is compared against stored
vectors with cosine similarity to find the best supporting context.

The service is exposed as a small, stateless FastAPI application so it can
be deployed independently, scaled horizontally, and probed with standard
liveness/readiness checks.

## Architecture

```mermaid
flowchart LR
    User[User] -->|HTTP| API[FastAPI API]
    API --> Retriever[PgVectorRetriever]
    Retriever --> PGV[(pgvector / PostgreSQL)]
    API --> Service[RagService]
    Service --> LLM[BedrockLLM - Claude]

    Doc[Raw documents] --> Ingestion[IngestionPipeline]
    Ingestion --> Embed[BedrockEmbeddings - Titan]
    Embed --> PGV
```

- **FastAPI API** (`bedrock_rag/main.py`) - HTTP surface: `/health`, `/ready`, `/query`.
- **RagService** (`bedrock_rag/service.py`) - orchestrates retrieve -> prompt -> generate.
- **PgVectorRetriever** (`bedrock_rag/retriever.py`) - cosine similarity search over pgvector.
- **BedrockEmbeddings** (`bedrock_rag/embeddings.py`) - Titan embeddings via `bedrock-runtime`.
- **BedrockLLM** (`bedrock_rag/llm.py`) - Claude generation via `bedrock-runtime`.
- **IngestionPipeline** (`bedrock_rag/ingestion.py`) - chunk, embed, and upsert documents.

See [`docs/architecture.md`](docs/architecture.md) for request and ingestion sequence diagrams.

## Features

- Retrieval-augmented answers grounded in your own document store.
- Pluggable pgvector-backed retriever with cosine similarity search.
- Lazy AWS/database client construction — safe to import and test without credentials.
- Typed configuration via `pydantic-settings`, loaded from environment variables or `.env`.
- Health and readiness endpoints for container orchestration.
- Production-ready Dockerfile (multi-stage, non-root, healthcheck) and Kubernetes manifests.

## Tech Stack

- **Language/runtime:** Python 3.11+
- **Web framework:** FastAPI + Uvicorn
- **LLM/embeddings:** Amazon Bedrock (Anthropic Claude, Amazon Titan) via `boto3`
- **Vector store:** PostgreSQL + `pgvector` via `psycopg`
- **Config:** `pydantic` / `pydantic-settings`
- **Quality:** `ruff`, `black`, `pytest`, pre-commit, GitHub Actions CI

## Getting Started

### Prerequisites

- Python 3.11 or 3.12
- PostgreSQL with the `pgvector` extension (for real retrieval/ingestion)
- AWS credentials with `bedrock:InvokeModel` permission (for real generation/embeddings)
- Docker (optional, for containerized runs)

### Install

```bash
make install
```

### Configure

```bash
cp .env.example .env
# edit .env with your AWS region, model ids, and PGVECTOR_DSN
```

### Run

```bash
make run
```

The API will be available at `http://localhost:8000`. Try it:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is retrieval-augmented generation?"}'
```

## Project Structure

```
.
├── src/bedrock_rag/
│   ├── __init__.py
│   ├── config.py          # Settings via pydantic-settings
│   ├── logging_config.py  # Logging setup
│   ├── embeddings.py      # BedrockEmbeddings (Titan)
│   ├── retriever.py       # PgVectorRetriever (cosine search)
│   ├── ingestion.py       # chunk_text + IngestionPipeline
│   ├── llm.py             # BedrockLLM (Claude)
│   ├── service.py         # RagService orchestration
│   └── main.py            # FastAPI app and routes
├── tests/                 # pytest suite
├── docs/                  # architecture and configuration docs
├── k8s/                   # Deployment + Service manifests
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Configuration

All configuration is via environment variables (see `.env.example`):

| Variable                 | Default                                             |
|---------------------------|-------------------------------------------------------|
| `AWS_REGION`              | `us-east-1`                                           |
| `BEDROCK_MODEL_ID`        | `anthropic.claude-3-5-sonnet-20240620-v1:0`          |
| `BEDROCK_EMBED_MODEL_ID`  | `amazon.titan-embed-text-v2:0`                       |
| `PGVECTOR_DSN`            | `postgresql://postgres:postgres@localhost:5432/rag`  |
| `TOP_K`                   | `5`                                                    |
| `LOG_LEVEL`               | `INFO`                                                |

See [`docs/configuration.md`](docs/configuration.md) for details.

## Deployment

### Docker

```bash
make docker
docker run --rm -p 8000:8000 --env-file .env aws-bedrock-rag:latest
```

The `Dockerfile` builds a slim multi-stage image, runs as a non-root user,
and defines a container `HEALTHCHECK` against `/health`.

### Kubernetes

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

The `Deployment` probes `/health` (liveness) and `/ready` (readiness), runs
as non-root, and defines CPU/memory requests and limits. The `Service`
exposes the workload internally as `aws-bedrock-rag` on port 80.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md)
and note that this project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

See [SECURITY.md](SECURITY.md) for how to report vulnerabilities.

## License

Licensed under the [MIT License](LICENSE).
