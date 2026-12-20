# Chrissy AI architecture and repository map

## Architecture decisions

- **Monorepo / GitHub source of truth:** application code, infrastructure definitions, dataset catalog and documentation live here.
- **Hugging Face container repository:** `Chrissy_ai` is reserved for built container images and deployment artifacts. It is not the dataset repository and must not be treated as the source of model weights or datasets.
- **Local-first inference:** Ollama or another OpenAI-compatible local model server runs on the user's machine. Private mode blocks remote model URLs by default.
- **Hybrid intelligence:** use open pretrained models behind a provider interface; do not attempt foundation-model pretraining from scratch. RAG is the primary path for private, changing knowledge.
- **RAG lifecycle:** ingest -> extract -> normalize -> chunk -> embed locally -> vector/hybrid retrieve -> rerank -> cite source.
- **Dataset lifecycle:** catalog -> license/provenance review -> explicit download -> checksum/revision manifest -> normalize -> deduplicate -> split -> quality checks -> evaluation or approved fine-tuning.
- **Private user data:** documents, embeddings, memories and conversations must be tenant-scoped and stored on private local infrastructure by default.

## Target repository map

```text
apps/
  frontend/                 # React, TypeScript, Vite, PWA
  backend/                  # FastAPI application and API routes
packages/
  ai-engine/                # model providers, prompts, orchestration, routing
  shared/                   # shared schemas and contracts
  project-generator/        # templates, file graph, ZIP export
ai-engine/                  # current Python intelligence services (incremental migration)
backend/
  app/api/                  # HTTP routes and dependencies
  app/core/                 # configuration, auth, security
  app/db/                   # SQLAlchemy models and sessions
  app/services/             # AI, retrieval, code analysis, extraction
  migrations/               # Alembic schema history
  tests/                    # backend tests
frontend/                   # current React app (future move to apps/frontend)
datasets/
  catalog.json              # dataset metadata only
  samples/                  # original small project examples
  schemas/                  # normalized data contract
  raw/                      # external downloads, ignored by Git
  processed/                 # normalized corpora, ignored by Git
  manifests/                 # provenance and checksum records
models/
  configs/                  # model profiles and runtime settings
  weights/                  # local model files, ignored by Git
database/                   # PostgreSQL/pgvector and Redis infrastructure
deployment/                 # Docker, Compose, reverse proxy and deployment files
scripts/                    # setup, model, dataset and maintenance utilities
docs/                       # architecture, API, security and operations
```

This map is the target architecture. Existing `backend/` and `frontend/` remain the active application paths until a tested migration is made; do not duplicate or move them prematurely.
