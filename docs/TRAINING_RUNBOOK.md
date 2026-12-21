# ChrissyGPT training runbook (from scratch)

## What is ready
- A proprietary byte-level Transformer architecture in `ai-engine/chrissy_model.py`.
- Foundation pretraining from random initialization: `scripts/pretrain_from_scratch.py`.
- A separate supervised instruction-tuning stage that accepts only verified ChrissyGPT foundation weights: `scripts/instruction_tune.py`.
- Dataset metadata, license-review gates, immutable-revision downloads, provenance manifests and JSONL validation: `datasets/catalog.json`, `scripts/dataset_manager.py`.
- A Kaggle free-GPU pilot notebook: `notebooks/chrissy_free_gpu_pretraining.ipynb`.
- Checkpoint metadata validation in the API runtime.

## Important limitation
The repository does not yet contain a trained checkpoint or a sufficiently large, reviewed instruction dataset. Passing CI validates software integration, not model intelligence. The small pilot is a pipeline test and is not expected to behave like ChatGPT. A real training run requires an available GPU session and a dataset whose current terms have been reviewed.

## Free-GPU foundation pilot
1. Open `notebooks/chrissy_free_gpu_pretraining.ipynb` in Kaggle.
2. Select a free GPU accelerator if available. Kaggle quotas and availability vary.
3. Review the current dataset card and license for `mbazaNLP/kinyarwanda_monolingual_v01.1`; preserve attribution and provenance.
4. Set `MODEL_REPO` to a private Hugging Face model repository you control.
5. Add a Kaggle secret named `HF_TOKEN` with write permission to that repository. Never commit the token.
6. Run the notebook from top to bottom. It creates a held-out validation split, trains from random initialization, saves the native checkpoint and provenance, then uploads the checkpoint privately.
7. Review training and validation loss. A falling training loss with worsening validation loss indicates overfitting.

## Dataset download policy

List catalog entries with `python scripts/dataset_manager.py list`. Downloads default to `--purpose training` and are blocked for datasets marked evaluation-only. Use `--purpose evaluation` only when preparing a held-out evaluation set. Datasets marked for manual license review require checking the current provider terms and an explicit `--allow-unreviewed-license` acknowledgement; this flag does not override an evaluation-only training restriction. Downloads resolve branches/tags to immutable Hub commits and save a provenance manifest alongside the raw files.

## Local foundation training
Install the dedicated training requirements:
```bash
pip install -r backend/requirements-training.txt
python scripts/pretrain_from_scratch.py \
  --train datasets/processed/kinyarwanda/train.txt \
  --validation datasets/processed/kinyarwanda/validation.txt \
  --output models/chrissy-small-foundation \
  --epochs 1 --batch-size 8 --context 256 --width 256 --layers 4 --heads 4
```
Use separate, deduplicated train and validation files. Never place test or demo examples in either file.

## Instruction tuning
Prepare reviewed JSONL rows using the exact schema:
`id, source, task, language, input, target, split`.
Only `train` and `validation` rows are consumed. Keep a separate test file untouched.
```bash
python scripts/dataset_manager.py validate datasets/processed/instructions/train-validation.jsonl
python scripts/instruction_tune.py \
  --data datasets/processed/instructions/train-validation.jsonl \
  --foundation models/chrissy-small-foundation \
  --output models/chrissy-small \
  --epochs 1 --batch-size 8
```
The instruction stage continues from Chrissy's own foundation checkpoint; it does not load a third-party model.

## Evaluation and installation
Evaluate only on held-out text:
```bash
python scripts/evaluate_chrissy.py \
  --checkpoint models/chrissy-small \
  --text datasets/processed/kinyarwanda/test.txt
```
After inspecting the evaluation report, install the checkpoint into the configured runtime path. Keep the foundation checkpoint as a backup. Never claim production readiness from one loss number or one generated sample.

## Free compute / storage policy
- Use genuinely free GPU allocations (for example Kaggle's free tier); do not assume unlimited sessions.
- Keep model weights and raw corpora outside Git. Use private Hugging Face storage for checkpoints if needed.
- Record dataset revision, license, attribution, split, hashes and processing steps.
- Do not upload personal data, secrets, private documents or unlicensed text.


## Checkpoint and compute safety
All supported foundation-training entry points enforce the same bounded model dimensions and a 100-million estimated-parameter ceiling before allocating the network. Instruction tuning and evaluation also validate the native architecture, random-initialization lineage, tokenizer metadata and checkpoint file sizes. These checks protect the local machine or free GPU session from malformed or unexpectedly large checkpoint configurations; they do not establish model quality.

Evaluation uses a held-out text file and scores each UTF-8 byte plus one EOS token exactly once. Padding is excluded from the loss. Keep the test corpus separate from both foundation pretraining and instruction-tuning data.

## Reproducible Hugging Face Job (optional)

`scripts/hf_job_train.py` pins the dataset to its resolved Hub commit and records the Chrissy-Ai source commit, dataset revision, input-file SHA-256 hashes and hyperparameters in `training_provenance.json`. For repeatable runs, pass an immutable dataset commit with `--dataset-revision <commit-sha>`; the resolved revision is recorded even when a branch name is supplied. The dataset manager also resolves download branches/tags to an immutable Hub commit and writes `datasets/raw/<key>/download_provenance.json` with the revision and catalog license-review state.

**Cost warning:** the Hugging Face Job configuration requests an `a10g-small` GPU. Do not assume this is free; hosted GPU Jobs may incur charges. With a zero budget, use an actually available free Kaggle GPU session as the primary path and do not submit a paid Job. Always check the provider's current pricing and quota before launching.
