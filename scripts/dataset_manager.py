#!/usr/bin/env python3
"""Explicit Hugging Face dataset download and normalized JSONL validation."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "datasets" / "catalog.json"
RAW = ROOT / "datasets" / "raw"
REQUIRED = {"id", "source", "task", "language", "input", "target", "split"}
SPLITS = {"train", "validation", "test", "demo"}
MAX_JSONL_LINE_BYTES = 1_000_000
MAX_FIELD_CHARACTERS = 100_000
MAX_RECORDS = 1_000_000


def bounded_lines(stream, path):
    number = 0
    while True:
        line = stream.readline(MAX_JSONL_LINE_BYTES + 1)
        if not line:
            return
        number += 1
        if len(line) > MAX_JSONL_LINE_BYTES or len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
            raise ValueError(f"{path}:{number}: JSONL row exceeds size limit")
        yield number, line


def load_catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def list_datasets():
    for item in load_catalog()["datasets"]:
        label = "review required" if item["license_review_required"] else "license recorded"
        print(f'{item["key"]:18} {item["repo_id"]:42} {label}')


def validate_jsonl(path):
    seen, fingerprints, count = set(), {}, 0
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in bounded_lines(stream, path):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict) or REQUIRED - row.keys():
                missing = REQUIRED - row.keys() if isinstance(row, dict) else REQUIRED
                raise ValueError(f"{path}:{number}: missing fields {sorted(missing)}")
            if not all(isinstance(row[k], str) and row[k].strip() for k in REQUIRED):
                raise ValueError(f"{path}:{number}: required fields must be non-empty strings")
            if any(len(row[k]) > MAX_FIELD_CHARACTERS for k in REQUIRED):
                raise ValueError(f"{path}:{number}: field exceeds character limit")
            if row["split"] not in SPLITS:
                raise ValueError(f"{path}:{number}: invalid split {row['split']}")
            if row["id"] in seen:
                raise ValueError(f"{path}:{number}: duplicate id {row['id']}")
            seen.add(row["id"])
            if row["split"] in {"train", "validation"}:
                fingerprint = (
                    " ".join(row["input"].casefold().split()),
                    " ".join(row["target"].casefold().split()),
                )
                previous = fingerprints.get(fingerprint)
                if previous and previous != row["split"]:
                    raise ValueError(f"{path}:{number}: train/validation content leakage")
                fingerprints[fingerprint] = row["split"]
            count += 1
            if count > MAX_RECORDS:
                raise ValueError(f"{path}: dataset exceeds {MAX_RECORDS} records")
    print(f"Validated {count} records: {path}")
    return count


def download(key, allow_unreviewed, revision="main", purpose="training"):
    items = {item["key"]: item for item in load_catalog()["datasets"]}
    if key not in items:
        raise ValueError(f"Unknown dataset {key!r}; run the list command.")
    item = items[key]
    if purpose not in {"training", "evaluation"}:
        raise ValueError("purpose must be 'training' or 'evaluation'.")
    if purpose == "training" and not item["training_allowed"]:
        raise PermissionError(
            f"{key} is catalogued as evaluation-only; training download is blocked."
        )
    if item["license_review_required"] and not allow_unreviewed:
        raise PermissionError(
            f"{key} needs manual license/terms review. After reviewing the current card, "
            "rerun with --allow-unreviewed-license if you accept its conditions."
        )
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install backend/requirements.txt first.") from exc

    # Resolve mutable tags/branches once, then download the immutable commit.
    info = HfApi().dataset_info(item["repo_id"], revision=revision)
    resolved_revision = getattr(info, "sha", None)
    if not isinstance(resolved_revision, str) or not resolved_revision.strip():
        raise RuntimeError("Hugging Face did not return an immutable dataset revision.")

    target = RAW / key
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=item["repo_id"], repo_type="dataset",
        revision=resolved_revision, local_dir=str(target),
    )
    provenance = {
        "dataset_key": key,
        "repository": item["repo_id"],
        "requested_revision": revision,
        "resolved_revision": resolved_revision,
        "license_declared_in_catalog": item["license"],
        "license_review_required": item["license_review_required"],
        "training_allowed_in_catalog": item["training_allowed"],
    }
    (target / "download_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Downloaded {item['repo_id']} at {resolved_revision} to {target}. "
        "Review the current dataset card and license before training."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    fetch = commands.add_parser("download")
    fetch.add_argument("key")
    fetch.add_argument("--revision", default="main", help="Dataset branch, tag or commit to resolve")
    fetch.add_argument("--purpose", choices=("training", "evaluation"), default="training")
    fetch.add_argument("--allow-unreviewed-license", action="store_true")
    check = commands.add_parser("validate")
    check.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "list":
            list_datasets()
        elif args.command == "download":
            download(args.key, args.allow_unreviewed_license, args.revision, args.purpose)
        else:
            validate_jsonl(args.path)
        return 0
    except (ValueError, PermissionError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
