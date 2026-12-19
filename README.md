# Chrissy AI

A multilingual AI workspace designed for conversations, file-aware assistance, and software-project generation. This repository starts with a secure, testable full-stack foundation.

## Stack
- Frontend: React, TypeScript, Vite
- API: Python, FastAPI, Pydantic
- AI: configurable OpenAI-compatible chat endpoint (provider credentials stay on the server)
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

## AI provider
Configure `AI_BASE_URL`, `AI_API_KEY`, and `AI_MODEL` in the backend environment. The backend uses an OpenAI-compatible `/chat/completions` endpoint. Without credentials, the API returns a clearly-labelled local demo response; it does not pretend a real model was called.

## Security
- Never put provider API keys in frontend variables.
- Keep `.env` files out of Git.
- Configure explicit production CORS origins.
- Use HTTPS and a managed secret store in production.

## Current scope
This is the first foundation milestone, not a claim that all planned AI capabilities are complete. RAG, document extraction, project scaffolding, authentication, persistence, and deployment hardening are planned as subsequent modules.
