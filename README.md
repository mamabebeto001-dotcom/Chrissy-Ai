# Chrissy AI

A multilingual AI workspace and proprietary AI-model project. The application
uses React/TypeScript and FastAPI. **ChrissyGPT is trained from random
initialization; no third-party pretrained model or tokenizer is its core brain.**

## Application
- React, TypeScript and Vite frontend; FastAPI backend.
- Argon2 authentication, signed JWTs and account-scoped conversation history.
- SQLAlchemy persistence (SQLite locally; PostgreSQL supported).
- Private PDF, DOCX, XLSX and text knowledge ingestion with lexical retrieval.
- Code analysis and downloadable full-stack project scaffolds.

## Run locally
Backend:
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
Frontend:
```bash
cd frontend
npm install
npm run dev
```
Set `VITE_API_URL=http://127.0.0.1:8000/api/v1` in `frontend/.env.local`
when the API is hosted elsewhere. Replace the development JWT secret before
using accounts outside local development.

## Windows quick start

Requirements: Python 3.11+ and Node.js 20+ (with npm), both available on PATH.
After downloading/cloning this repository, double-click `start_chrissy_windows.bat`.
It creates the Python virtual environment, installs dependencies, creates local
environment files, applies database migrations, installs frontend packages, and
opens the API and web app in separate terminal windows.

- Web app: http://127.0.0.1:5173
- API health: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

Keep both terminal windows open while using Chrissy AI. The first setup needs
an internet connection to install Python and Node packages. The launcher does
not train the language model; the app reports the model as not trained until a
valid native ChrissyGPT checkpoint is installed.

## Chrissy's own model
- Decoder-only Transformer with a Chrissy-owned UTF-8 byte tokenizer.
- Random initialization; no Qwen, Llama, DeepSeek, GPT or other pretrained
  weights/tokenizers are loaded.
- Initial small profile: width 256, 4 layers, 4 attention heads, context 256.
- Model checkpoints are stored outside Git under `models/chrissy-small`.
- Missing checkpoints produce an honest not-trained status; no third-party fallback.

### Training stages
1. **Foundation pretraining:** licensed raw UTF-8 text; use
   `scripts/pretrain_from_scratch.py` with separate train/validation files.
2. **Instruction training:** reviewed prompt/response JSONL data via
   `scripts/instruction_tune.py`, initialized from the saved foundation checkpoint.
3. **Evaluation:** held-out multilingual, reasoning, coding, factuality and
   safety tests before enabling real use.

Install the optional training dependencies:
```bash
pip install -r backend/requirements-training.txt
```

### Free GPU route (no paid GPU jobs)
Use the notebook `notebooks/chrissy_free_gpu_pretraining.ipynb` in Kaggle
Notebooks and select a free GPU accelerator. Kaggle free GPU availability and
weekly quotas vary; sessions are temporary. The notebook uploads the finished
checkpoint to a private Hugging Face model repository, so configure a Kaggle
secret named `HF_TOKEN` with write permission. Hugging Face is used for storage
and dataset hosting, not as a paid training requirement.

Prepare a dataset repository containing:
- `train.txt` — reviewed UTF-8 training corpus.
- `validation.txt` — separate held-out UTF-8 validation corpus.

Only use datasets whose current license/terms permit model training. Record
provenance, source URLs, license, language and collection date; remove PII and
sensitive material; deduplicate before splitting. Do not mix validation/test
data into training. The five committed Kinyarwanda seed examples are demo-only,
not a real training corpus. A tiny run is a pipeline smoke test, not a
ChatGPT-equivalent model.

### Download a trained checkpoint
Install a checkpoint downloaded from your private Hugging Face model repository:
```bash
pip install huggingface_hub
python scripts/install_chrissy_checkpoint.py --repo YOUR_HF_USERNAME/chrissygpt-kinyarwanda-pilot
pip install -r backend/requirements-training.txt
```
The installer checks that the checkpoint is ChrissyGPT with random initialization
and the Chrissy byte tokenizer before accepting it. Set `CHRISSY_MODEL_PATH` if
you use another directory. Restart the backend to load the checkpoint.

## API highlights
- `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`
- `GET /api/v1/models/status` — native checkpoint readiness
- `POST /api/v1/chat` — native ChrissyGPT when a checkpoint is installed
- `GET/POST /api/v1/conversations` — account-scoped history
- `POST /api/v1/knowledge/documents` — private document ingestion
- `POST /api/v1/knowledge/search` — private lexical retrieval
- `POST /api/v1/projects/generate-zip` — downloadable project scaffold

## Current truth
The software and training pipeline are in the repository. No verified large
training corpus, completed GPU run or production-quality trained model is
claimed yet. A capable assistant requires much more licensed data, compute,
instruction training, safety work and independent evaluation.


## Training runbook

For the complete free-GPU foundation pretraining, instruction-tuning, held-out evaluation, dataset governance and checkpoint workflow, see [`docs/TRAINING_RUNBOOK.md`](docs/TRAINING_RUNBOOK.md). The repository includes the training code and Kaggle notebook; a real GPU run and reviewed training corpus are still required before Chrissy can answer from learned model weights.

## Foundation architecture

See [FOUNDATION_ARCHITECTURE.md](docs/FOUNDATION_ARCHITECTURE.md) for the current system logic, component responsibilities, security boundaries, training pipeline, and remaining production gates.


## Free-GPU execution guide

Follow [`docs/FREE_GPU_EXECUTION.md`](docs/FREE_GPU_EXECUTION.md) for the exact Kaggle free-GPU pilot, dataset review, instruction-tuning, held-out evaluation and checkpoint release gates. Kaggle quotas vary; no paid GPU job is required or assumed.
