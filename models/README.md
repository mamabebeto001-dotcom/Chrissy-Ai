# Chrissy proprietary model

ChrissyGPT is initialized randomly and trained by this repository. No Qwen, Llama,
DeepSeek, GPT or other pretrained model/tokenizer is loaded in the core path.

## Initial architecture
The first `chrissy-small` profile is a decoder-only Transformer (256 hidden
width, 4 layers, 4 attention heads, 256-token context) with a deterministic
UTF-8 byte tokenizer. It is a small engineering baseline, not a ChatGPT-scale
model. The larger profile is a future target, not yet trained.

## Dataset contract
Normalized JSONL records must contain `id, source, task, language, input, target,
split`. Only `train` and `validation` are consumed. Demo/test records are
excluded. Keep a truly held-out validation split and document provenance,
license, language balance, deduplication, privacy and quality review. The
five committed Kinyarwanda examples are demo-only and insufficient for training
a useful assistant.

## Local training
```bash
pip install -r backend/requirements-training.txt
python scripts/train_from_scratch.py --data datasets/processed/corpus/train.jsonl --data datasets/processed/corpus/validation.jsonl --output models/chrissy-small --epochs 3
```
Use a CUDA GPU when available. The output contains model weights, tokenizer
metadata, config, resumable checkpoint and training manifest. Add `--resume`
to continue with the same architecture. Model files are git-ignored.

## Hugging Face GPU job
The manual GitHub Actions workflow submits an A10G job and uploads the complete
ChrissyGPT model. There is intentionally no base-model input. `HF_TOKEN` needs
dataset read/model write permissions and the account needs Jobs access/credits.
A completed run proves execution only; evaluate multilingual quality, safety,
reasoning and code before deployment.
