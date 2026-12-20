import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("train_lora", ROOT / "scripts/train_lora.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def record(identifier, split):
    return {
        "id": identifier, "source": "test", "task": "chat", "language": "rw",
        "input": "Ikibazo", "target": "Igisubizo", "split": split,
    }


def test_demo_records_are_excluded(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [record("demo-1", "demo"), record("train-1", "train"), record("val-1", "validation")])
    rows = MODULE.read_records([path])
    assert {row["id"] for row in rows} == {"train-1", "val-1"}


def test_requires_train_and_validation(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [record("demo-1", "demo")])
    try:
        MODULE.read_records([path])
        assert False, "Expected split validation error"
    except ValueError as exc:
        assert "No train records" in str(exc)


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    write_jsonl(path, [record("same", "train"), record("same", "validation")])
    try:
        MODULE.read_records([path])
        assert False, "Expected duplicate ID error"
    except ValueError as exc:
        assert "Duplicate" in str(exc)
