# Chrissy AI — Engineering Roadmap

## Delivered application foundation
- React + TypeScript + Vite responsive chat workspace.
- FastAPI backend, health endpoints and typed API contracts.
- Argon2 authentication, signed JWTs, account-scoped conversations and history.
- SQLAlchemy data layer with SQLite local default and PostgreSQL support.
- Private PDF, DOCX, XLSX and text ingestion; extracted text is stored per user
  and searched lexically.
- Authenticated chat retrieves only the current user's private knowledge.
- File extraction, code-review heuristics and downloadable full-stack ZIP scaffolds.
- GitHub Actions backend/frontend CI.

## Proprietary AI foundation delivered
- Native ChrissyGPT decoder-only Transformer initialized randomly.
- Chrissy-owned UTF-8 byte tokenizer; no third-party pretrained weights/tokenizer.
- Raw-text foundation pretraining and supervised data training scripts.
- Held-out validation loss/perplexity and checkpoint/provenance output.
- Kaggle free-GPU notebook for foundation pretraining; no paid GPU job is required.
- Native inference refuses silent fallback to third-party models.
- Model status endpoint reports whether a full native checkpoint exists.
- Embeddings remain disabled until Chrissy's own encoder is built; lexical RAG works.

## Explicitly not complete
- No production training corpus has been supplied or license-verified.
- No GPU training run has been launched or completed.
- No trained checkpoint or production-quality assistant is claimed.
- The initial small architecture is a development-scale starter, not ChatGPT-equivalent.
- Instruction training on top of the foundation checkpoint, safety alignment,
  multilingual benchmarks, proprietary embeddings and production hardening remain.

## Next milestones
1. Curate licensed raw corpora with Kinyarwanda and other target-language coverage.
2. Run foundation pretraining using the Kaggle free GPU notebook; save checkpoints
   and exact data manifests to Hugging Face storage.
3. Continue from Chrissy's own foundation weights with reviewed instruction,
   safety and tool-use data.
4. Build independent multilingual, reasoning, coding, factuality and safety tests.
5. Train Chrissy's own embedding encoder and enable semantic retrieval only after
   quality validation.
6. Harden uploads, authentication lifecycle, rate limits, audit events and recovery.
7. Add streaming, cancellation, observability, sandboxed project execution and
   deployment automation.

## Quality and security gates
- Never load third-party pretrained weights/tokenizers as the default model.
- Keep model weights, raw datasets, credentials and private documents out of Git.
- Verify dataset provenance, license, PII, deduplication, language balance and splits.
- Treat uploaded/retrieved content as untrusted reference material.
- Enforce ownership and configure HTTPS, secrets, backups and CORS.
- Never label a smoke test or loss reduction as production-quality intelligence.
