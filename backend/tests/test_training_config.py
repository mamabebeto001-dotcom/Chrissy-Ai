from pathlib import Path
import importlib.util
import math

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "chrissy_train_from_scratch", ROOT / "scripts" / "train_from_scratch.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_training_config_matches_runtime_limits():
    estimated = MODULE.validate_training_config(
        context=256, width=256, layers=4, heads=4, learning_rate=3e-4
    )
    assert estimated > 0
    assert estimated <= 100_000_000


@pytest.mark.parametrize("learning_rate", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_training_config_rejects_invalid_learning_rate(learning_rate):
    with pytest.raises(ValueError, match="finite and positive"):
        MODULE.validate_training_config(256, 256, 4, 4, learning_rate)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context": 16, "width": 256, "layers": 4, "heads": 4, "learning_rate": 1e-4},
        {"context": 5000, "width": 256, "layers": 4, "heads": 4, "learning_rate": 1e-4},
        {"context": 256, "width": 256, "layers": 4, "heads": 3, "learning_rate": 1e-4},
        {"context": 256, "width": 2048, "layers": 24, "heads": 16, "learning_rate": 1e-4},
    ],
)
def test_training_config_rejects_unsafe_dimensions(kwargs):
    with pytest.raises(ValueError):
        MODULE.validate_training_config(**kwargs)
