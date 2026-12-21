import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_seed_dataset_is_valid():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/dataset_manager.py"), "validate",
         str(ROOT / "datasets/samples/kinyarwanda_seed.jsonl")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Validated 5 records" in result.stdout


def test_catalog_keys_are_unique():
    catalog = json.loads((ROOT / "datasets/catalog.json").read_text(encoding="utf-8"))
    keys = [item["key"] for item in catalog["datasets"]]
    assert len(keys) == len(set(keys))



def test_validation_rejects_train_validation_leakage(tmp_path):
    path = tmp_path / "leak.jsonl"
    rows = [
        {"id": "a", "source": "test", "task": "chat", "language": "en",
         "input": "Same prompt", "target": "Same answer", "split": "train"},
        {"id": "b", "source": "test", "task": "chat", "language": "en",
         "input": " same   PROMPT ", "target": "same answer", "split": "validation"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/dataset_manager.py"), "validate", str(path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "train/validation content leakage" in result.stderr


def test_validation_rejects_oversized_jsonl_line(tmp_path):
    path = tmp_path / "oversized.jsonl"
    row = {"id": "a", "source": "test", "task": "chat", "language": "en",
           "input": "x" * 1_000_000, "target": "answer", "split": "train"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/dataset_manager.py"), "validate", str(path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "size limit" in result.stderr


def test_download_pins_revision_and_writes_provenance(tmp_path, monkeypatch):
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location(
        "dataset_manager", ROOT / "scripts" / "dataset_manager.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RAW", tmp_path / "raw")

    calls = {}

    class FakeApi:
        def dataset_info(self, repo_id, revision):
            calls["lookup"] = (repo_id, revision)
            return types.SimpleNamespace(sha="abc123immutable")

    def fake_snapshot_download(**kwargs):
        calls["download"] = kwargs
        return str(kwargs["local_dir"])

    fake_hub = types.SimpleNamespace(HfApi=FakeApi, snapshot_download=fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    module.download("gsm8k", allow_unreviewed=False, revision="v1")
    assert calls["lookup"] == ("openai/gsm8k", "v1")
    assert calls["download"]["revision"] == "abc123immutable"
    manifest = json.loads(
        (tmp_path / "raw" / "gsm8k" / "download_provenance.json").read_text(encoding="utf-8")
    )
    assert manifest["resolved_revision"] == "abc123immutable"
    assert manifest["repository"] == "openai/gsm8k"



def _load_dataset_manager():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "dataset_manager_policy_test", ROOT / "scripts" / "dataset_manager.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_download_blocks_evaluation_only_dataset():
    import pytest
    module = _load_dataset_manager()
    with pytest.raises(PermissionError, match="evaluation-only"):
        module.download("mbpp", allow_unreviewed=True, purpose="training")


def test_download_requires_explicit_license_review_override():
    import pytest
    module = _load_dataset_manager()
    with pytest.raises(PermissionError, match="manual license/terms review"):
        module.download("kinyarwanda_monolingual", allow_unreviewed=False)


def test_download_rejects_unknown_purpose():
    import pytest
    module = _load_dataset_manager()
    with pytest.raises(ValueError, match="purpose must be"):
        module.download("gsm8k", allow_unreviewed=False, purpose="production")
