# Chrissy AI — Engineering Roadmap

## Delivered application foundation
- React + TypeScript + Vite responsive chat workspace.
- FastAPI backend, health endpoints and typed API contracts.
- Argon2 authentication, signed JWTs, account-scoped conversations and history.
- SQLAlchemy data layer with SQLite local default and PostgreSQL support.
- Private document ingestion for PDF, DOCX, XLSX and text; extracted text is
  chunked, stored per user and searchable with lexical retrieval.
- Authenticated chat retrieves only the current user's private knowledge.
- File extraction, code-review heuristics and downloadable full-stack project ZIPs.
- GitHub Actions backend/frontend CI.

## Proprietary AI foundation delivered
- Native ChrissyGPT decoder-only Transformer architecture initialized randomly.
- Chrissy-owned UTF-8 byte tokenizer; no third-party tokenizer or weights.
- Raw-text foundation pretraining pipeline in `scripts/pretrain_from_scratch.py`.
- Supervised prompt/response training pipeline in `scripts/train_from_scratch.py`.
- Held-out validation loss/perplexity reporting, checkpoint export and provenance manifest.
- Manual Hugging Face A10G GPU workflows for raw-text pretraining and supervised training.
- Native inference path refuses silent fallback to third-party models.
- Model status endpoint reports whether a full native checkpoint exists.
- Embeddings are disabled until Chrissy's own encoder is built; lexical RAG remains available.
- Model weights and dataset payloads remain outside Git.

## Explicitly not complete
- No production training corpus has been supplied or verified.
- No GPU training job has been launched or completed.
- No trained checkpoint is currently claimed.
- The initial small architecture is not ChatGPT-equivalent and will not provide
  useful assistant behavior without substantial training.
- Instruction tuning, safety alignment, multilingual benchmark evaluation,
  proprietary embeddings, streaming, agent sandboxing and production deployment
  hardening remain future work.

## Next milestones
1. Curate and license-audit large raw corpora with Kinyarwanda and other target-language coverage.
2. Run and monitor foundation pretraining on Hugging Face GPU Jobs; retain checkpoints and exact data manifests.
3. Build reviewed instruction/safety/tool-use data and run supervised training from Chrissy's own weights.
4. Build independent multilingual, reasoning, coding, factuality and safety evaluation suites.
5. Train Chrissy's own embedding encoder and enable semantic retrieval only after quality validation.
6. Harden uploads, authentication lifecycle, rate limits, audit events and account recovery.
7. Add streaming, cancellation, observability, sandboxed project execution and deployment automation.

## Quality and security gates
- Never load third-party pretrained weights/tokenizers as the default model.
- Treat third-party providers, if ever added, as explicit optional connectors only.
- Keep model weights, raw datasets, credentials and private documents out of Git.
- Verify dataset provenance, license, PII, deduplication, language balance and split isolation.
- Treat uploaded/retrieved content as untrusted reference material.
- Enforce ownership on all persisted resources and configure HTTPS, secrets, backups and CORS.
- Never label a smoke test, demo response or loss reduction as production-quality intelligence.
