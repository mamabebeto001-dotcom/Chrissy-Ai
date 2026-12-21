"""Validated normalized instruction dataset reader with leakage/resource guards."""
from __future__ import annotations

import json
from pathlib import Path

FIELDS = {"id", "source", "task", "language", "input", "target", "split"}
MAX_JSONL_LINE_BYTES = 1_000_000


def bounded_lines(stream, path):
    line_no = 0
    while True:
        line = stream.readline(MAX_JSONL_LINE_BYTES + 1)
        if not line:
            return
        line_no += 1
        if len(line) > MAX_JSONL_LINE_BYTES or len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
            raise ValueError(f"{path}:{line_no}: JSONL row exceeds size limit")
        yield line_no, line
MAX_RECORDS = 1_000_000
MAX_FIELD_CHARACTERS = 100_000


def read_records(paths):
    rows = []
    seen_ids = set()
    content_splits = {}

    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for line_no, line in bounded_lines(stream, path):
                if not line.strip():
                    continue
                if len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
                    raise ValueError(f"{path}:{line_no}: JSONL row exceeds size limit")
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
                if not isinstance(row, dict) or not FIELDS.issubset(row):
                    raise ValueError(f"{path}:{line_no}: missing normalized fields")
                if row["split"] not in {"train", "validation"}:
                    continue
                for key in ("id", "source", "task", "language", "input", "target"):
                    value = row[key]
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{path}:{line_no}: invalid {key}")
                    if len(value) > MAX_FIELD_CHARACTERS:
                        raise ValueError(f"{path}:{line_no}: {key} exceeds character limit")
                if row["id"] in seen_ids:
                    raise ValueError(f"Duplicate record id: {row['id']}")
                seen_ids.add(row["id"])

                # Identical prompt/answer pairs in both splits leak validation data.
                fingerprint = (
                    " ".join(row["input"].casefold().split()),
                    " ".join(row["target"].casefold().split()),
                )
                previous_split = content_splits.get(fingerprint)
                if previous_split and previous_split != row["split"]:
                    raise ValueError(
                        f"{path}:{line_no}: identical input/target appears in "
                        "both train and validation splits"
                    )
                content_splits[fingerprint] = row["split"]
                rows.append(row)
                if len(rows) > MAX_RECORDS:
                    raise ValueError(f"Dataset exceeds {MAX_RECORDS} usable records")

    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if not train:
        raise ValueError("No train records found.")
    if not validation:
        raise ValueError("No validation records found.")
    return train, validation
