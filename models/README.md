# Chrissy proprietary model

ChrissyGPT is initialized randomly and trained by this repository. No Qwen,
Llama, DeepSeek, GPT or other pretrained model/tokenizer is loaded in the core
path.

## Initial architecture
The first `chrissy-small` profile is a decoder-only Transformer (256 hidden
width, 4 layers, 4 attention heads, 256-token context) with a deterministic
UTF-8 byte tokenizer. It is an engineering baseline, not a ChatGPT-scale model.
The larger profile is a future target, not yet trained.

## Dataset contract
Normalized JSONL records must contain `id, source, task, language, input, target,
split`. Only `train` and `validation` are consumed. Demo/test records are
excluded. Keep a truly held-out validation split and document provenance,
license, language balance, deduplication, privacy and quality review. The five
committed Kinyarwanda examples are demo-only and insufficient for training a
useful assistant.

## Two-stage training

### 1. Foundation pretraining
Use a large, deduplicated, licensed raw-text corpus split into separate files.
The free-GPU Kaggle notebook currently runs this stage. It initializes ChrissyGPT
from random weights and saves `config.json`, `model.pt`, `tokenizer.json`
and a training manifest.

### 2. Supervised instruction training
Prepare reviewed normalized JSONL records with substantial prompt/response
coverage. Then continue from the foundation checkpoint (not from random weights):

```bash
pip install -r backend/requirements-training.txt
python scripts/instruction_tune.py \
  --data datasets/processed/instructions/train-validation.jsonl \
  --foundation models/chrissy-small-foundation \
  --output models/chrissy-small \
  --epochs 1 --batch-size 8
```

The input file must include both `train` and `validation` records. The script
verifies the foundation config and loads its ChrissyGPT weights strictly before
training. It never loads an external model/tokenizer. Keep the foundation
checkpoint unchanged as a recoverable baseline.

### 3. Evaluation
Evaluate on a separate test set that was never used in either training stage.
Measure multilingual quality (especially Kinyarwanda), factuality, reasoning,
coding, instruction following, safety and memorization/privacy leakage.

## Free compute and storage
Use the Kaggle free GPU notebook for the foundation pilot; availability and
weekly quotas vary. Hugging Face is used only for gated dataset access and
private checkpoint storage, not paid GPU jobs. Do not make training dependent
on paid GPU services. Store checkpoint weights outside Git.

## Important readiness status
The repository contains model architecture and training infrastructure, not a
production corpus or trained model. A notebook definition is not proof that a
GPU run occurred. The pilot corpus and small architecture are only an initial
pipeline validation; they do not establish useful assistant capability.
