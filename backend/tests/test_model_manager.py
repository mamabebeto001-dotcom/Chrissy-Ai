import json
from pathlib import Path
import sys
import pytest

REPO_ROOT=Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0,str(REPO_ROOT))
from scripts.model_manager import ModelManagerError,load_profiles

def test_curated_profiles_are_native_chrissy_architectures():
    profiles=load_profiles()
    assert "chrissy-small" in profiles
    assert all(item["architecture"]=="ChrissyGPT" for item in profiles.values())

def test_invalid_profile_name_is_rejected(tmp_path:Path):
    path=tmp_path/"profiles.json"
    path.write_text(json.dumps({"profiles":{"bad profile":{"architecture":"ChrissyGPT","width":256,"layers":4,"heads":4,"context":256}}}),encoding="utf-8")
    with pytest.raises(ModelManagerError): load_profiles(path)

def test_third_party_model_profiles_are_rejected(tmp_path:Path):
    path=tmp_path/"profiles.json"
    path.write_text(json.dumps({"profiles":{"external":{"model":"qwen:3b","role":"general_chat"}}}),encoding="utf-8")
    with pytest.raises(ModelManagerError): load_profiles(path)
