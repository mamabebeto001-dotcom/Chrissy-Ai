# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "huggingface_hub>=0.30",
#   "torch>=2.4",
#   "transformers>=4.46,<5",
#   "peft>=0.13,<1",
#   "accelerate>=1.1,<2",
# ]
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""Hugging Face Jobs entrypoint for Chrissy AI LoRA training.

Downloads reviewed train/validation JSONL files from a Hub dataset repo,
clones the pinned Chrissy AI source revision, runs its trainer, and uploads
the resulting adapter to a model repository. Never logs tokens.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", required=True, help="Hub dataset repo, e.g. owner/chrissy-data")
    parser.add_argument("--train-file", default="train.jsonl")
    parser.add_argument("--validation-file", default="validation.jsonl")
    parser.add_argument("--model-repo", required=True, help="Destination model repo, e.g. owner/chrissy-kinyarwanda-lora")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--revision", default="main", help="Chrissy AI Git commit SHA or branch")
    parser.add_argument("--private", action="store_true", help="Create destination model repo as private")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN secret was not provided to this Hugging Face Job.")

    with tempfile.TemporaryDirectory(prefix="chrissy-training-") as temp:
        root = Path(temp)
        source = root / "Chrissy-Ai"
        subprocess.run(
            ["git", "clone", "--no-checkout", "--depth", "1",
             "https://github.com/mamabebeto001-dotcom/Chrissy-Ai.git", str(source)],
            check=True,
        )
        subprocess.run(["git", "-C", str(source), "checkout", args.revision], check=True)
        data_dir = root / "data"
        data_dir.mkdir()
        train_path = hf_hub_download(
            repo_id=args.dataset_repo, repo_type="dataset", filename=args.train_file,
            local_dir=str(data_dir), token=token,
        )
        validation_path = hf_hub_download(
            repo_id=args.dataset_repo, repo_type="dataset", filename=args.validation_file,
            local_dir=str(data_dir), token=token,
        )
        output = root / "adapter"
        command = [
            sys.executable, str(source / "scripts" / "train_lora.py"),
            "--data", train_path, "--data", validation_path,
            "--base-model", args.base_model, "--output", str(output),
            "--epochs", str(args.epochs), "--learning-rate", str(args.learning_rate),
            "--batch-size", str(args.batch_size), "--max-length", str(args.max_length),
        ]
        subprocess.run(command, cwd=source, check=True)

        api = HfApi(token=token)
        api.create_repo(repo_id=args.model_repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            repo_id=args.model_repo, repo_type="model", folder_path=str(output),
            commit_message="Upload Chrissy AI LoRA training adapter",
        )
        print(f"Training complete. Adapter uploaded to https://huggingface.co/{args.model_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
