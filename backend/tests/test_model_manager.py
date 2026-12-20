import json
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.model_manager import ModelManagerError, load_profiles


def test_curated_profiles_are_valid():
    profiles = load_profiles()
    assert "embeddings" in profiles
    assert profiles["embeddings"]["role"] == "embeddings"


def test_invalid_profile_name_is_rejected(tmp_path: Path):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"profiles": {"bad profile": {"model": "qwen:3b"}}}), encoding="utf-8")
    with pytest.raises(ModelManagerError):
        load_profiles(path)


def test_model_argument_cannot_contain_whitespace(tmp_path: Path):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"profiles": {"bad": {"model": "ollama pull qwen"}}}), encoding="utf-8")
    with pytest.raises(ModelManagerError):
        load_profiles(path)
