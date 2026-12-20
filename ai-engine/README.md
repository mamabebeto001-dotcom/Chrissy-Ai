# AI Engine

Target home for modular intelligence services. The currently active implementation is under `backend/app/services/`; migrate modules here only with tests and import compatibility.

Planned modules:
- `providers/`: Ollama/local OpenAI-compatible adapters and model capability discovery.
- `orchestration/`: request planning, tool routing, retries and context budgeting.
- `rag/`: ingestion, chunking, embeddings, hybrid search, reranking and citations.
- `memory/`: explicit user-controlled memory and retention.
- `agents/`: project-building, code-review and research agents with scoped tools.
- `multimodal/`: document, image, audio and video pipelines.
- `evaluation/`: language, reasoning, code and retrieval evaluation harnesses.

Private mode is a runtime property, not a prompt instruction: remote network model endpoints must be rejected by the provider layer unless the owner explicitly opts out.
