# Chrissy AI — Engineering Roadmap

## Foundation delivered
- React + TypeScript responsive chat shell.
- FastAPI service and provider adapter for OpenAI-compatible APIs.
- Server-side environment configuration; no provider secret in browser code.
- Health endpoint, typed chat payloads, baseline service tests.
- Language instruction utilities for Kinyarwanda, English, French, Swahili, Spanish, Portuguese, Arabic and Chinese.
- Text chunking and lexical retrieval baseline.
- Deterministic static-web project starter endpoint.
- GitHub Actions CI workflow.

## Database foundation delivered
- SQLAlchemy engine/session setup with SQLite local default and PostgreSQL URL support.
- User, conversation and message relational models with ownership foreign keys and query indexes.
- Database schema is defined but is not yet exposed through public conversation endpoints; Alembic migrations and authenticated access are still required.

## Next milestones
1. Alembic migrations, secure user registration/login, token lifecycle and account-isolated conversation APIs.
2. Secure authentication, refresh-token rotation, rate limits, audit events and account isolation.
3. File upload pipeline with malware scanning, MIME verification, PDF/DOCX/XLSX extraction and storage quotas.
4. Embeddings and persistent vector search with citations and per-user access controls.
5. Tool orchestration for repository inspection, code generation, tests, packaging and safe project export.
6. Streaming responses, cancellation, retry policy, usage metering and observability.
7. Production deployment, backups, disaster recovery, load tests and security review.

## Quality gates
- Never expose provider keys to the frontend.
- Treat uploaded documents and retrieved text as untrusted input.
- Enforce user ownership on every persisted resource.
- Run tests, dependency scanning and secret scanning on every pull request.
- Do not label demo or lexical retrieval as production-grade model reasoning.
