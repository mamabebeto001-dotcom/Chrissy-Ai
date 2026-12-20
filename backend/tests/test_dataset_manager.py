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
