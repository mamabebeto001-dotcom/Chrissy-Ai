# Chrissy AI — Engineering Roadmap

## Foundation delivered
- React + TypeScript responsive chat shell with browser-local conversation persistence.
- FastAPI service and OpenAI-compatible provider adapter; local-first private AI mode is the default and blocks remote model URLs unless explicitly opted out. Ollama-compatible local inference is supported.
- Local model status endpoint checks Ollama availability without returning credentials; chat header displays local model readiness.
- Health endpoints, typed chat payloads and baseline service tests.
- Language instruction utilities for Kinyarwanda, English, French, Swahili, Spanish, Portuguese, Arabic and Chinese.
- Text chunking and lexical retrieval baseline, now persisted in a per-user private knowledge base.
- Deterministic static-web and full-stack React/Vite + FastAPI starter project generators.\n- Safe in-memory ZIP export endpoint for generated starter projects, with file/path/size limits.
- Baseline code review API flags possible hard-coded secrets, dynamic eval, debugger statements and TODO/FIXME markers; it never executes submitted code.\n- Chat workspace button downloads a runnable full-stack starter ZIP.
- In-memory extraction for UTF-8 source files plus PDF, DOCX and XLSX; 10 MiB upload limit and no permanent upload storage.
- Chat UI document attachment sends extracted text into the prompt; text is capped at 24,000 characters in the browser.
- GitHub Actions CI workflow.

## Database and account foundation delivered
- SQLAlchemy engine/session setup with SQLite local default and PostgreSQL URL support.
- User, conversation and message relational models with ownership foreign keys and query indexes.
- Password hashing with Argon2 and signed, expiring bearer access tokens.
- Registration, login and current-account endpoints.
- Authenticated conversation create/list/read/delete and message storage endpoints.
- Conversation endpoints scope every read and write to the authenticated account.

## Knowledge base milestone delivered\n- Authenticated document ingestion for supported PDF, DOCX, XLSX and text formats (10 MiB request limit).\n- Extracted text is chunked and stored with a content hash; original uploaded binaries are not retained.\n- Per-user document listing, duplicate detection, deletion and lexical search; ownership isolation covered by API tests.\n- Added optional local Ollama embeddings (`/api/embed`), persisted vectors as portable JSON text, semantic ranking and lexical fallback. Embedding failures do not block document ingestion; semantic-only search returns a clear service error when the local model is unavailable.\n- Authenticated chat automatically retrieves the current user's relevant private document excerpts and adds them as untrusted reference context; guest chats do not access stored documents.\n- pgvector indexing, streaming and deeper RAG evaluation remain next steps.\n\n## Next milestones
1. Verify Alembic migrations and CI; add frontend build and end-to-end auth/chat tests.
2. Refresh-token rotation, rate limits, audit events, password reset and account lifecycle.
3. Harden file uploads with malware scanning, MIME/signature verification, archive-bomb defenses, quotas and optional private object storage.
4. Add local embeddings, pgvector-backed semantic/hybrid retrieval, citations and automatic retrieval context in chat.
5. Expand code intelligence with language-aware parsers, security scanners, refactoring suggestions and AI-assisted fixes; current checks are heuristic only.
6. Streaming responses, cancellation, retry policy, usage metering and observability.
7. Production deployment, backups, disaster recovery, load tests and security review.

## Quality gates
- Replace the development JWT secret with a unique high-entropy secret in every deployment.
- Never expose provider keys to the frontend.
- Treat uploaded documents and retrieved text as untrusted input.
- Enforce user ownership on every persisted resource.
- Run tests, dependency scanning and secret scanning on every pull request.
- Do not label demo mode or lexical retrieval as production-grade model reasoning.


## Dataset workspace added
- Curated dataset catalog with task/language/license metadata and explicit training/evaluation guidance.
- Normalized JSONL schema and five original Kinyarwanda seed records.
- CLI to list candidates, download one selected Hugging Face dataset, and validate JSONL records.
- Raw and processed third-party datasets plus model weights are excluded from Git.

## Local model operations milestone

- Added curated Ollama profiles for general chat, coding and embeddings.
- Added a safe CLI to list profiles, pull an approved profile and inspect installed models.
- Kept model weights outside Git and documented private loopback configuration.
- Added tests for profile validation and unsafe model identifiers.
- Remaining: execute the full CI suite, benchmark model quality and memory use on target hardware, and add model-version pinning/health monitoring.
