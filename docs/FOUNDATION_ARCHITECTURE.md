# Chrissy AI — Foundation Architecture and Logic Map

**Purpose:** record the foundation that exists in the repository, the contract between its components, and the work still required before a public production launch. This document is an implementation map, not a claim that the model is already trained or that every planned capability is complete.

## 1. Product and model principles

- ChrissyGPT is intended to be an independently initialized model trained from licensed/open data.
- The runtime must reject checkpoints declaring a third-party pretrained source or non-random initialization.
- Do not silently fall back to a hosted commercial model. If the native checkpoint is unavailable, expose an explicit demo/untrained state.
- Keep training data provenance, license, source, and split information auditable.
- Prefer free compute and open datasets; document the limits of free GPU sessions and checkpoint storage.

## 2. Runtime request flow

1. The React client validates that the message is non-empty and sends JSON to the FastAPI API.
2. Pydantic validates roles, message length, message count, language and total context size.
3. The chat route rejects client-provided system messages. Trusted instructions are constructed server-side.
4. For a saved conversation, authenticate the user and verify conversation ownership before reading its history.
5. Read at most the latest 40 stored user/assistant messages. Ignore legacy system-role rows.
6. For authenticated users, retrieve relevant chunks only from their own knowledge documents. Candidate retrieval is bounded to 1,000 chunks; at most four snippets, 2,000 characters each, are supplied to the model.
7. Retrieved text is treated as untrusted reference material, not instructions. The system asks the model to cite filenames and admit when the documents do not answer the question.
8. The native runtime generates a response. If no valid trained checkpoint is available, return a transparent demo response; never claim that the demo is model intelligence.
9. The client stores the user and assistant turns in the owned conversation. Guest conversations remain local to the browser.

## 3. API surface

- `/health`: liveness.
- `/health/ready`: readiness probe that verifies a database query and returns 503 when the database is unavailable.
- `/api/v1/auth/register`, `/login`, `/me`: account lifecycle and authenticated identity.
- `/api/v1/conversations`: create/list conversations; retrieve owned history; append messages; delete owned conversation. List and message-history endpoints support bounded offset/limit pagination (maximum page size 100). Each conversation is capped at 500 stored messages.
- `/api/v1/chat`: chat request and native model response.
- `/api/v1/files/extract-text`: bounded text extraction from supported file types.
- `/api/v1/knowledge/documents`: authenticated private document ingestion/list/delete and chunk retrieval.
- `/api/v1/projects/generate`, `/generate-zip`: deterministic static/full-stack starter generation.
- `/api/v1/code/analyze`: code analysis endpoint.
- `/api/v1/models/status`: report native model readiness only after checkpoint validation.

## 4. Data ownership and persistence

- Users own conversations and knowledge documents through database foreign keys.
- Conversation and document reads are scoped by authenticated user ID.
- Deleting a conversation/document cascades to its child records.
- Guest chat history is browser-local; authenticated history is stored in the backend database.
- Private knowledge retrieval is scoped to the current user's document IDs.
- Do not store API secrets, raw passwords, or training credentials in the repository.

## 5. Security and resource controls already present

- Passwords are hashed; authentication uses signed bearer tokens.
- Production configuration rejects the development JWT secret, secrets shorter than 32 characters, and wildcard CORS origins.
- Token lifetime, generation-token limit and embedding timeout are validated against safe bounds.
- Conversation and document endpoints enforce ownership.
- Client-supplied system prompts are rejected.
- Chat messages have per-message and total-context character limits, and the number of turns is bounded.
- Document extraction caps upload size, extracted characters, PDF pages, workbook sheets/rows, and Office archive expansion.
- Uploaded filenames are sanitized.
- Knowledge retrieval has candidate, snippet-count, and snippet-length limits. The standalone knowledge search is bounded to 2,000 candidate chunks, and document listing is capped at 100 records per response.
- Project ZIP generation limits file count and total uncompressed content and validates generated paths.
- Native checkpoint metadata is validated before model allocation; dimensions and estimated parameter count are bounded, metadata file sizes are capped, and checkpoint weights are limited to 512 MiB.
- Readiness checks database connectivity rather than reporting ready unconditionally.
- CI runs backend tests, smoke tests, frontend build, Python compilation, and notebook JSON validation.

## 6. Native model and training pipeline

- Architecture: repository-owned ChrissyGPT Transformer and tokenizer.
- Initialization: random initialization only for the foundation model.
- Training stages: corpus validation/deduplication → tokenizer build → foundation pretraining → held-out evaluation → instruction tuning → evaluation → checkpoint packaging → runtime validation.
- Checkpoint contract: architecture/config metadata and model weights must match the runtime; provenance must identify native random initialization.
- Evaluation: held-out text loss/perplexity and generation sanity checks are implemented.
- Free GPU workflow: Kaggle notebook/runbook provides a path to train and export checkpoints.
- A training notebook or script is not proof of a completed training run. A verified checkpoint and evaluation report are required.

## 7. Frontend behavior

- React + TypeScript interface with guest and authenticated modes.
- Sign-in/register, conversation list, conversation loading, new chat, message sending, file upload, model status banner, and full-stack ZIP download.
- Guest history is stored in local storage; signed-in history uses the API.
- The interface clearly identifies the untrained/demo state.

## 8. Remaining work before production

The foundation is not production-complete until these are implemented and verified:

1. A real training corpus with documented licenses, provenance, language balance, deduplication and quality filtering.
2. Actual free-GPU pretraining and instruction-tuning runs, with checkpoint artifacts and reproducible evaluation reports.
3. Persistent, tested rate limiting and abuse controls (prefer a shared backend store for multi-worker deployments).
4. Database migrations, backup/restore drills, production database configuration and retention/deletion policies.
5. Robust token-budget-aware context selection and long-conversation summarization.
6. Streaming responses, cancellation, retries and idempotency for interrupted requests.
7. Stronger auth lifecycle: refresh/revocation strategy, email verification/recovery and deployment secret validation.
8. Automated tests for every API ownership boundary, document parser edge case, retrieval isolation, ZIP path and frontend workflow.
9. Real browser/mobile end-to-end tests and accessibility checks.
10. Deployment monitoring, structured logs, metrics, alerting, privacy review and incident procedures.
11. Full-stack generator expansion: database migrations, auth, tests, environment validation, Docker/dev scripts and safe project-specific requirements.
12. Mobile packaging and offline/local runtime strategy, including hardware capability checks.

## 9. Definition of “90% foundation”

A percentage is meaningful only against a fixed checklist. The repository has a useful runnable skeleton and many core flows, but the following are separate milestones:

- **Foundation code:** API, frontend, persistence, native model runtime, retrieval, project scaffold, tests and documentation.
- **Model readiness:** completed training, verified checkpoint, held-out evaluation and instruction-following quality.
- **Production readiness:** security review, scale, monitoring, backup, deployment and operational validation.

Do not label the entire product “90% complete” until the checklist is measured and the training/production gates have evidence. Current code progress must not be confused with model capability.
