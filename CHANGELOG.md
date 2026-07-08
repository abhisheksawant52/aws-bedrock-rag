# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-07-08

### Added

- Initial FastAPI RAG service with `/health`, `/ready`, and `/query` endpoints.
- `embeddings.py` (Titan embeddings via Bedrock), `retriever.py` (pgvector cosine search),
  `ingestion.py` (chunk, embed, upsert), `llm.py` (Claude generation via Bedrock), and
  `service.py` (retrieval-augmented orchestration).
- Dockerfile, Kubernetes manifests, tests, and documentation.
- Open-source hygiene: LICENSE, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CI, pre-commit.
