# Data infrastructure

Current application database models and migrations live in `backend/app/db/` and `backend/migrations/`.

Target local-first stack:
- PostgreSQL for durable accounts, conversations, documents and metadata.
- pgvector for embeddings and similarity retrieval.
- Redis for optional job queues, caching and ephemeral coordination.
- Private local filesystem/object storage for uploaded originals and derived artifacts.

SQLite remains the development default. Add pgvector migrations and Redis only with integration tests and a documented local Compose profile.
