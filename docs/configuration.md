# Configuration

The service is configured entirely through environment variables (or a local
`.env` file, see `.env.example`). Values are loaded via `pydantic-settings`
in `src/bedrock_rag/config.py`.

| Variable                  | Default                                            | Description                                                        |
|----------------------------|-----------------------------------------------------|----------------------------------------------------------------------|
| `AWS_REGION`               | `us-east-1`                                         | AWS region used for the Bedrock `bedrock-runtime` client.            |
| `BEDROCK_MODEL_ID`         | `anthropic.claude-3-5-sonnet-20240620-v1:0`         | Bedrock model id used for answer generation.                        |
| `BEDROCK_EMBED_MODEL_ID`   | `amazon.titan-embed-text-v2:0`                      | Bedrock model id used to embed text for retrieval and ingestion.    |
| `PGVECTOR_DSN`             | `postgresql://postgres:postgres@localhost:5432/rag` | PostgreSQL connection string for the `pgvector` document store.     |
| `TOP_K`                    | `5`                                                  | Default number of context chunks retrieved per query.               |
| `LOG_LEVEL`                | `INFO`                                              | Root logging level (e.g. `DEBUG`, `INFO`, `WARNING`).                |

## Notes

- Copy `.env.example` to `.env` and adjust values for local development.
- In production, prefer injecting these as environment variables (e.g. via
  Kubernetes `Secret`/`ConfigMap`) rather than shipping a `.env` file.
- The AWS credentials used to reach Bedrock are resolved by the standard
  `boto3` credential chain (environment variables, shared config, instance
  role, etc.) and are not configured directly by this service.
