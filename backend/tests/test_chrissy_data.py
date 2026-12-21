import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("chrissy_data", ROOT / "scripts" / "chrissy_data.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def record(record_id, split, input_text="Hello", target="Hi"):
    return {
        "id": record_id, "source": "test", "task": "chat", "language": "en",
        "input": input_text, "target": target, "split": split,
    }


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_read_records_returns_train_and_validation(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [record("a", "train"), record("b", "validation", "Question", "Answer")])
    train, validation = MODULE.read_records([path])
    assert [row["id"] for row in train] == ["a"]
    assert [row["id"] for row in validation] == ["b"]


def test_read_records_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [record("same", "train"), record("same", "validation", "Other", "Text")])
    with pytest.raises(ValueError, match="Duplicate record id"):
        MODULE.read_records([path])


def test_read_records_rejects_train_validation_content_leakage(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [record("a", "train"), record("b", "validation", " hello ", "HI ")])
    with pytest.raises(ValueError, match="both train and validation"):
        MODULE.read_records([path])


def test_read_records_rejects_oversized_jsonl_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = record("a", "train", "x" * MODULE.MAX_JSONL_LINE_BYTES)
    write_rows(path, [row])
    with pytest.raises(ValueError, match="size limit"):
        MODULE.read_records([path])
