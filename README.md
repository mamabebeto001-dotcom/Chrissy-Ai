# Chrissy AI

A multilingual AI workspace designed for conversations, file-aware assistance, and software-project generation. This repository contains an evolving full-stack foundation.

## Stack
- Frontend: React, TypeScript, Vite
- API: Python, FastAPI, Pydantic
- Database: SQLAlchemy, SQLite locally, PostgreSQL supported
- Authentication: Argon2 password hashing and signed JWT bearer tokens
- AI: local-first OpenAI-compatible model endpoint (Ollama supported); private mode is enabled by default
- Quality: pytest, typed API contracts, GitHub Actions

## Quick start

### API
```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
```

Set a unique, high-entropy `JWT_SECRET_KEY` in `.env` before using accounts outside local development. Then initialize the database and start the API:

```bash
alembic upgrade head
uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

### Web app
```bash
cd frontend
npm install
npm run dev
```
Set `VITE_API_URL=http://127.0.0.1:8000/api/v1` in `frontend/.env.local` if the API is not running at the default address.

## Account API
- `POST /api/v1/auth/register` — create an account and receive an access token.
- `POST /api/v1/auth/login` — sign in and receive an access token.
- `GET /api/v1/auth/me` — retrieve the authenticated account.
- `GET /api/v1/models/status` — check whether the configured local Ollama model server is reachable (does not expose secrets).
- `GET /api/v1/conversations` — list the current account's conversations.
- `POST /api/v1/conversations` — create a conversation.
- `GET /api/v1/conversations/{id}` — read a conversation and its messages.
- `POST /api/v1/conversations/{id}/messages` — store a user or assistant message.
- `DELETE /api/v1/conversations/{id}` — delete an owned conversation.
- `POST /api/v1/knowledge/documents` — extract and index a private document (PDF, DOCX, XLSX and supported text files).
- `GET /api/v1/knowledge/documents` — list the signed-in user's indexed documents.
- `POST /api/v1/knowledge/search` — lexical, semantic or hybrid search over the signed-in user's document chunks.
- `DELETE /api/v1/knowledge/documents/{id}` — remove a document and its chunks.

Send `Authorization: Bearer <access_token>` to protected endpoints. Conversation and knowledge-base access is scoped to the authenticated account. Original uploaded files are not retained; extracted text chunks and a content hash are stored for retrieval. If local Ollama embeddings are available, chunks are embedded during ingestion and semantic search is enabled; otherwise the API safely falls back to lexical search.

## Private local AI
The default is `PRIVATE_AI_MODE=true`; configure a local Ollama-compatible server using `AI_BASE_URL=http://127.0.0.1:11434/v1` and `AI_MODEL=llama3.2`. Start Ollama and run `ollama pull llama3.2`. For semantic document search also run `ollama pull nomic-embed-text`; configure `EMBEDDING_BASE_URL` and `EMBEDDING_MODEL`. Both chat and embedding traffic remain loopback-only while private mode is enabled. Remote providers require explicitly setting `PRIVATE_AI_MODE=false`.

## Datasets
The `datasets/` directory contains a curated catalog, normalized JSONL schema, original Kinyarwanda seed examples, and a license-aware download/validation utility. Run `python scripts/dataset_manager.py list` to browse, or `python scripts/dataset_manager.py download gsm8k` to fetch one selected corpus. Third-party corpora are not bundled in Git. Review each current dataset card, license, attribution and split before use. See `datasets/README.md`.

## Database migrations
Run `alembic upgrade head` from the `backend` directory to create or update tables. Use `alembic downgrade -1` to reverse the latest migration in development. Back up production data before any migration rollback.

## Security
- Never put provider API keys in frontend variables.
- Keep `PRIVATE_AI_MODE=true` for on-device inference; remote model routing requires an explicit opt-out.
- Keep `.env` files out of Git.
- Replace the example JWT secret with a unique random secret in every deployment.
- Configure explicit production CORS origins.
- Use HTTPS and a managed secret store in production.
- Use database backups and restrict database credentials.

## Current scope
Authentication, conversation storage, private document ingestion, account-scoped hybrid retrieval, local embeddings, and private knowledge context in authenticated chat are implemented. The frontend offers account flows, conversation history, file extraction and project ZIP generation. A curated Ollama model manager is available through `python scripts/model_manager.py profiles`, `python scripts/model_manager.py pull embeddings`, and `python scripts/model_manager.py show`. Model weights remain outside Git. pgvector acceleration, streaming, full coding-agent execution, and production deployment hardening remain future milestones.
