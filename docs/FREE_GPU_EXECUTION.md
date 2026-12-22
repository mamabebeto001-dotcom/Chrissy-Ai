# ChrissyGPT free-GPU execution and release gate

This is the operational path from the current software foundation to a real, reproducible native checkpoint. It deliberately does not claim that training has happened merely because CI passes.

## 0. Non-negotiable rules

- Train ChrissyGPT from random initialization. Do not load a pretrained model or tokenizer.
- Use only datasets whose current cards, source rights, license and attribution requirements have been reviewed.
- Keep train, validation and final test splits separate. Never use test data for training or model selection.
- Never commit raw corpora, model weights, Hugging Face tokens, Kaggle secrets or private user data.
- Kaggle free GPU availability and quotas vary. Do not submit a paid Hugging Face Job; the existing hosted A10G workflow is billable.
- A pilot checkpoint is an engineering milestone, not evidence of ChatGPT-level ability.

## 1. Prepare the free Kaggle session

1. Sign in to Kaggle and open the repository notebook:
   `notebooks/chrissy_free_gpu_pretraining.ipynb`.
2. Save a private copy to your Kaggle account.
3. In Notebook Settings, select an available GPU accelerator and enable Internet. Restart the session if Kaggle requests it.
4. Add a Kaggle secret named `HF_TOKEN` with write access to a **private** Hugging Face model repository. Do not paste the token into a notebook cell or commit it.
5. Change `MODEL_REPO` in the notebook to your own `username/repository`.
6. Before running the dataset cell, read the current dataset card and terms for `mbazaNLP/kinyarwanda_monolingual_v01.1`. The repository catalog records CC-BY-4.0 and requires manual review. Preserve attribution to Mbaza NLP Community and the original authors; do not republish source text.

## 2. Run the foundation pilot

Run the notebook from the first cell to the last. It:
- checks that CUDA is available;
- fetches the selected Kinyarwanda corpus;
- creates a deterministic held-out validation split;
- trains the native ChrissyGPT Transformer from random weights;
- writes `config.json`, `model.pt`, `tokenizer.json`, a training manifest and dataset provenance;
- uploads the checkpoint to the private Hugging Face model repository.

The default 5,000-document run is intentionally a small pilot. Watch GPU memory, elapsed time, training loss and validation loss. Stop if the GPU runs out of memory; reduce batch size before changing the architecture. Do not increase the corpus or model dimensions blindly.

## 3. Review the checkpoint

Download the private checkpoint only after confirming the notebook completed and the files exist. Inspect:
- `training_manifest.json`: initialization, data paths/hashes, device, seed and per-epoch metrics;
- `dataset_provenance.json`: dataset identity, split sizes and license declaration;
- `config.json` and `tokenizer.json`: native architecture and byte-tokenizer compatibility.

A decreasing training loss is not enough. Validation loss should also improve without a widening train/validation gap. Keep the checkpoint private until provenance and evaluation are reviewed.

## 4. Add instruction tuning data

Foundation pretraining learns text continuation; it does not automatically teach reliable assistant behavior. Prepare a separate, curated JSONL file with one object per line and these required string fields:

`id, source, task, language, input, target, split`

Use only `train` and `validation` rows in this file. Keep a distinct, untouched test set. Remove duplicates, personal information, secrets, unsafe examples and material without training rights. Include high-quality Kinyarwanda and other target languages only when the data is genuinely reviewed and licensed.

Validate before training:

```bash
python scripts/dataset_manager.py validate datasets/processed/instructions/train-validation.jsonl
```

Then run supervised instruction tuning from the Chrissy foundation checkpoint:

```bash
python scripts/instruction_tune.py ^
  --data datasets/processed/instructions/train-validation.jsonl ^
  --foundation models/chrissy-small-foundation ^
  --output models/chrissy-small ^
  --epochs 1 --batch-size 8
```

On Kaggle/Linux, replace Windows line-continuation carets with backslashes or put the command on one line. The instruction trainer accepts native ChrissyGPT weights only; it does not use a third-party model.

## 5. Evaluate before installing

Run the evaluation script on a held-out text file that was not used in either training stage:

```bash
python scripts/evaluate_chrissy.py --checkpoint models/chrissy-small --text datasets/processed/kinyarwanda/test.txt
```

Review loss and perplexity, but also manually test a fixed multilingual prompt suite for:
- coherent Kinyarwanda, English, French and Swahili responses;
- following instructions and answering the actual question;
- factuality and honest uncertainty;
- refusal and safety behavior;
- repetition, malformed UTF-8, empty output and latency.

Record prompts, expected behavior, actual outputs, model revision and evaluator. Do not promote a checkpoint based on a single sample or a single loss metric.

## 6. Install the verified checkpoint

After review, place the complete checkpoint in `models/chrissy-small` or use the installer:

```bash
python scripts/install_chrissy_checkpoint.py --repo YOUR_HF_USERNAME/YOUR_PRIVATE_MODEL_REPO
```

Set `HF_TOKEN` as an environment variable for a private repository. Install PyTorch using `backend/requirements-training.txt`, restart the backend, and verify the model status and chat endpoint. Keep a copy of the previous checkpoint before replacing it.

## 7. Release criteria

Do not label the model production-ready until all are true:
- dataset license and provenance are reviewed and recorded;
- the foundation and instruction stages are reproducible from pinned inputs;
- train/validation/test leakage checks pass;
- held-out multilingual and safety evaluations are documented;
- checkpoint loads through the native runtime with strict state-dict validation;
- CI, migrations, smoke tests and real inference checks pass;
- limitations are disclosed to users.

## Current status

The repository contains a native model architecture, training scripts, dataset controls, evaluation and installation tooling, and a Kaggle pilot notebook. No completed, independently evaluated production checkpoint is implied by those files. A real free-GPU session and reviewed instruction data are still required. If no free GPU quota is available, wait for the quota reset rather than silently switching to a paid service.
