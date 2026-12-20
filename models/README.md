# Local model management

Chrissy AI uses Ollama as its first local model runtime. Model weights are never committed to Git; Ollama stores them in its own model directory. The repository contains only profile metadata and management scripts.

## Manage models

Run these commands from the repository root:

```bash
python scripts/model_manager.py profiles
python scripts/model_manager.py pull embeddings
python scripts/model_manager.py pull chat-small
python scripts/model_manager.py pull coding-small
python scripts/model_manager.py show
```

The manager uses the installed Ollama CLI with argument arrays (not a shell command string) and only allows model names declared in `models/configs/profiles.json`. Downloads can be large and require an internet connection. Review the upstream model card, license and hardware requirements before pulling a model.

## Configure Chrissy AI

In `backend/.env`:

```dotenv
PRIVATE_AI_MODE=true
AI_BASE_URL=http://127.0.0.1:11434/v1
AI_MODEL=qwen2.5:3b
EMBEDDING_BASE_URL=http://127.0.0.1:11434
EMBEDDING_MODEL=nomic-embed-text
```

Start Ollama, pull the selected profiles, then start the backend. The chat endpoint expects an OpenAI-compatible chat-completions API; document embeddings use Ollama's `/api/embed` API. The model server and embeddings server are restricted to loopback while private mode is enabled.

## Model roles

| Role | Profile | Purpose |
| --- | --- | --- |
| General chat | `chat-small`, `chat-balanced` | Multilingual conversation and reasoning |
| Coding | `coding-small`, `coding-balanced` | Code generation and explanation |
| Embeddings | `embeddings` | Private document retrieval |

These are starter choices, not promises of language quality or hardware fit. Benchmark Kinyarwanda, English, French and Swahili on your actual device before selecting a default. Larger models may need substantial RAM/VRAM and disk space. Quantization reduces resource use but can affect output quality.

## Operational rules

- Never upload private user documents to public model services in private mode.
- Never expose Ollama's port to the public internet.
- Keep model weights, caches and user data out of Git.
- Pin and review model versions before production rollout.
- Keep chat, coding, embedding and reranking roles independently configurable.


## Fine-tune a project adapter

Chrissy supports optional supervised LoRA fine-tuning; it does not train a foundation model from scratch. Use a reviewed, sufficiently large dataset with separate `train` and `validation` records in the normalized JSONL format. The trainer deliberately ignores `demo` and `test` records and refuses to start if either required split is absent.

Install training dependencies in a dedicated environment:

```bash
pip install -r backend/requirements-training.txt
python scripts/train_lora.py --data datasets/processed/kinyarwanda/train.jsonl --base-model Qwen/Qwen2.5-0.5B-Instruct
```

Repeat `--data` for additional JSONL files. The default output is `models/adapters/chrissy-kinyarwanda`. Training downloads the selected base model from Hugging Face and can consume several GB of disk and memory. A CUDA GPU is strongly recommended; CPU training can be extremely slow. Keep the adapter and checkpoints out of Git.

**Current data readiness:** the committed Kinyarwanda starter file contains five `demo` examples only. It is useful for a smoke test but is not a valid training corpus. Curate and review real train/validation examples before launching a run; do not relabel the demo examples as training data merely to bypass the guard.
