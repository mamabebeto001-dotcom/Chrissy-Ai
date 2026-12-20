# Hugging Face GPU training

Chrissy AI launches training as an explicitly manual GitHub Actions workflow. GitHub stores the source and launch configuration; Hugging Face Jobs supplies the GPU; the trained LoRA adapter is uploaded to a Hugging Face model repository.

## One-time requirements

1. Add a GitHub Actions repository secret named `HF_TOKEN`. The token must be allowed to create/manage Jobs, read the selected dataset repo, and create/write the destination model repo.
2. Your Hugging Face account must have a positive Jobs compute credit balance. GPU time is billable.
3. Create a Hugging Face **dataset** repository containing:
   - `train.jsonl` with curated records whose `split` is `train`.
   - `validation.jsonl` with separate held-out records whose `split` is `validation`.
4. Each JSONL row must include `id`, `source`, `task`, `language`, `input`, `target`, and `split`. Do not upload private/personal data or data without training rights. Keep demo/test examples out of train and validation.

The current five Kinyarwanda seed examples are marked `demo`; they are deliberately rejected as training data. Do not relabel them to force a run.

## Launch

Open GitHub → Actions → **Chrissy AI Hugging Face GPU Training** → Run workflow. Supply dataset repo, train/validation filenames and destination model repo. The workflow submits an A10G-small Job with a four-hour limit. The output model repository defaults to private.

The workflow does not run on every push. It runs only when manually dispatched. The GitHub runner forwards the token as a Hugging Face Job secret; the token is not committed to Git.

## Outputs and limits

The Job clones the selected Chrissy AI source revision, downloads the two dataset files, runs `scripts/train_lora.py`, and uploads the adapter, tokenizer files and training manifest to the selected model repository. The current trainer is a starter LoRA implementation, not foundation-model pretraining. Evaluate Kinyarwanda, English, French and Swahili quality, safety, and regression tests before connecting an adapter to production inference.

If the Job fails before training, check the GitHub Actions log and Hugging Face Jobs logs. Common causes include missing/under-scoped `HF_TOKEN`, no positive compute credits, inaccessible dataset repo, invalid JSONL, or missing train/validation examples.
