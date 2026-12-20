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

Send `Authorization: Bearer <access_token>` to protected endpoints. Conversation access is scoped to the authenticated account.

## AI provider
Configure `AI_BASE_URL`, `AI_API_KEY`, and `AI_MODEL` in the backend environment. The backend uses an OpenAI-compatible `/chat/completions` endpoint. Without credentials, the API returns a clearly-labelled local demo response; it does not pretend a real model was called.

## Database migrations
Run `alembic upgrade head` from the `backend` directory to create or update tables. Use `alembic downgrade -1` to reverse the latest migration in development. Back up production data before any migration rollback.

## Security
- Never put provider API keys in frontend variables.\n- Keep `PRIVATE_AI_MODE=true` for on-device inference; remote model routing requires an explicit opt-out.
- Keep `.env` files out of Git.
- Replace the example JWT secret with a unique random secret in every deployment.
- Configure explicit production CORS origins.
- Use HTTPS and a managed secret store in production.
- Use database backups and restrict database credentials.

## Current scope
Authentication and server-side conversation storage APIs are implemented as backend foundations. The current frontend still has browser-local chat persistence and is not yet wired to account login or the conversation endpoints. Vector RAG, streaming, full coding-agent execution, and production deployment hardening remain future milestones.
