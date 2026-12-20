# Chrissy AI

A multilingual AI workspace and a proprietary AI-model project. The application
uses a React/TypeScript frontend and FastAPI backend. **The default model is
ChrissyGPT, built from random initialization; no third-party pretrained model
or tokenizer is used as the core brain.**

## Application
- Frontend: React, TypeScript, Vite
- API: Python, FastAPI
- Database: SQLAlchemy (SQLite locally; PostgreSQL supported)
- Accounts: Argon2 password hashing and signed JWTs
- Workspace: chat history, private document ingestion/search, code analysis,
  and downloadable full-stack project scaffolds

## Run the application

### Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
alembic upgrade head
uvicorn app.main:app --reload
```

Set a unique high-entropy `JWT_SECRET_KEY` before using accounts beyond local
development. The API docs are available at `http://127.0.0.1:8000/docs`.

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Set `VITE_API_URL=http://127.0.0.1:8000/api/v1` in `frontend/.env.local`
when the API uses a different address.

## Chrissy's proprietary model

The default inference route loads only the native ChrissyGPT checkpoint from
`models/chrissy-small`. If the checkpoint is missing, the API reports that the
model is not trained; it does not silently route prompts to Ollama, Qwen, Llama,
DeepSeek, GPT, or a remote provider.

### Architecture and tokenizer
- Decoder-only Transformer, initially 256 hidden width, 4 layers, 4 heads,
  256-token context.
- Chrissy-owned deterministic UTF-8 byte tokenizer (no pretrained tokenizer).
- Model weights initialized randomly by Chrissy's training code.
- Model weights/checkpoints are git-ignored and remain outside the source repo.

### Training stages
1. **Foundation pretraining:** raw, licensed UTF-8 text with a held-out validation
   corpus. Run `scripts/pretrain_from_scratch.py`.
2. **Instruction training:** reviewed normalized JSONL prompt/response records.
   Run `scripts/train_from_scratch.py`.
3. **Evaluation:** separate held-out multilingual, reasoning, coding and safety
   tests before enabling production use.

Install PyTorch in a dedicated environment:
```bash
pip install -r backend/requirements-training.txt
python scripts/pretrain_from_scratch.py --train datasets/processed/raw/train.txt --validation datasets/processed/raw/validation.txt --output models/chrissy-small
```
For supervised prompt/response training:
```bash
python scripts/train_from_scratch.py --data datasets/processed/instruction/train.jsonl --data datasets/processed/instruction/validation.jsonl --output models/chrissy-small --epochs 3
```

The five committed Kinyarwanda seed examples are tagged `demo` and excluded
from training. They are not a real training corpus. Do not relabel them to
force a run. Review dataset licensing, provenance, PII, duplicates, language
balance and quality. A successful small training run is not evidence of a
ChatGPT-equivalent model.

### Hugging Face GPU jobs
Two manual GitHub Actions workflows are provided:
- `Chrissy AI — Foundation pretraining from scratch`: licensed raw text files.
- `Chrissy AI — Train proprietary model from scratch`: normalized JSONL
  instruction records.

Both submit an A10G Hugging Face Job and upload the full native checkpoint,
tokenizer and manifest. There is no base-model input. `HF_TOKEN` must have
dataset read/model write access; the account also needs HF Jobs access and
compute credits. Neither workflow has been launched/verified yet.

## Private knowledge base
Authenticated users can upload supported PDF, DOCX, XLSX and text documents.
Original uploaded binaries are not retained; extracted text chunks are stored
per user. Retrieval uses lexical matching until Chrissy's own embedding encoder
is built. Third-party embedding models are not used by default.

## Main API routes
- `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`
- `GET /api/v1/models/status` — native ChrissyGPT checkpoint readiness
- `POST /api/v1/chat` — chat using the native model when a checkpoint exists
- `GET/POST /api/v1/conversations` — account-scoped conversation history
- `POST /api/v1/knowledge/documents` — private document ingestion
- `POST /api/v1/knowledge/search` — private lexical retrieval
- `POST /api/v1/projects/generate-zip` — downloadable starter project

## Security and operations
- Keep `.env` files and model weights out of Git.
- Replace the example JWT secret and configure explicit production CORS.
- Use HTTPS, managed secrets, database backups and restricted credentials.
- Retrieved document text is untrusted reference data, not system instructions.
- Do not expose development services directly to the public internet.

## Readiness
The software foundation and from-scratch training pipelines are in the repo.
A production-quality proprietary model still requires a large reviewed corpus,
GPU training, instruction data, safety work and independent evaluation. No
trained Chrissy model or completed GPU run is claimed at this stage.
