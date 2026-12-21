# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.30,<1.0", "torch>=2.4"]
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""Run native ChrissyGPT training with pinned source/data revisions and provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", required=True)
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--train-file", default="train.txt")
    parser.add_argument("--validation-file", default="validation.txt")
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--revision", default="main", help="Chrissy-Ai git branch, tag or commit")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN secret was not provided to this Job.")

    api = HfApi(token=token)
    dataset_info = api.dataset_info(args.dataset_repo, revision=args.dataset_revision)
    dataset_revision = dataset_info.sha

    with tempfile.TemporaryDirectory(prefix="chrissy-from-scratch-") as tmp:
        root = Path(tmp)
        source = root / "Chrissy-Ai"
        subprocess.run(
            ["git", "clone", "--no-checkout",
             "https://github.com/mamabebeto001-dotcom/Chrissy-Ai.git", str(source)],
            check=True,
        )
        subprocess.run(["git", "-C", str(source), "checkout", args.revision], check=True)
        source_revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()

        data = root / "data"
        data.mkdir()
        train = hf_hub_download(
            repo_id=args.dataset_repo, repo_type="dataset", filename=args.train_file,
            revision=dataset_revision, local_dir=str(data), token=token,
        )
        validation = hf_hub_download(
            repo_id=args.dataset_repo, repo_type="dataset", filename=args.validation_file,
            revision=dataset_revision, local_dir=str(data), token=token,
        )

        output = root / "chrissy-model"
        command = [
            sys.executable, str(source / "scripts" / "pretrain_from_scratch.py"),
            "--train", train, "--validation", validation, "--output", str(output),
            "--epochs", str(args.epochs), "--context", str(args.context),
            "--width", str(args.width), "--layers", str(args.layers),
            "--heads", str(args.heads), "--batch-size", str(args.batch_size),
        ]
        subprocess.run(command, cwd=source, check=True)

        manifest = {
            "model": "ChrissyGPT",
            "training_method": "random_initialization",
            "pretrained_source": None,
            "source_repository": "mamabebeto001-dotcom/Chrissy-Ai",
            "source_revision": source_revision,
            "dataset_repository": args.dataset_repo,
            "dataset_revision": dataset_revision,
            "train_file": args.train_file,
            "train_sha256": sha256_file(train),
            "validation_file": args.validation_file,
            "validation_sha256": sha256_file(validation),
            "hyperparameters": {
                "epochs": args.epochs, "context": args.context,
                "width": args.width, "layers": args.layers,
                "heads": args.heads, "batch_size": args.batch_size,
            },
        }
        (output / "training_provenance.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        api.create_repo(
            repo_id=args.model_repo, repo_type="model",
            private=args.private, exist_ok=True,
        )
        api.upload_folder(
            repo_id=args.model_repo, repo_type="model", folder_path=str(output),
            commit_message="Publish original ChrissyGPT weights, tokenizer and pinned training provenance",
        )
        print(
            f"ChrissyGPT uploaded to https://huggingface.co/{args.model_repo} "
            f"(source {source_revision[:12]}, dataset {dataset_revision[:12]})."
        )


if __name__ == "__main__":
    main()
