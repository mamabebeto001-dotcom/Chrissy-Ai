# Deployment

Target local development and self-hosted deployment:
- Docker Compose for API, frontend, PostgreSQL/pgvector and optional Redis.
- Local model runtime (Ollama) on the host or a private network.
- Persistent volumes for database, model cache and private document storage.
- Health checks, backups, structured logs and explicit resource limits.

Do not publish model ports or database ports to the public internet by default. The Hugging Face repository `Chrissy_ai` is a container repository; use it for versioned container images only, not user documents, datasets or model weights.
