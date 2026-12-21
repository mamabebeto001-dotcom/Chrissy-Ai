import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from pretrain_from_scratch import Windows  # noqa: E402


def test_training_windows_include_last_complete_context(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("a" * 512, encoding="utf-8")

    dataset = Windows([str(corpus)], context=256)

    # 512 text bytes plus EOS produce 513 tokens, so two complete
    # next-token windows are available.
    assert len(dataset) == 2
    x, y = dataset[1]
    assert x.shape == y.shape == (256,)


def test_training_windows_reject_too_short_corpus(tmp_path):
    corpus = tmp_path / "short.txt"
    corpus.write_text("short", encoding="utf-8")

    with pytest.raises(ValueError, match="needs at least"):
        Windows([str(corpus)], context=256)


def test_foundation_training_config_respects_runtime_budget():
    estimated = MODULE.validate_training_config(256, 256, 4, 4, 3e-4, 1, 8)
    assert estimated <= MODULE.MAX_MODEL_PARAMETERS


@pytest.mark.parametrize(
    "args",
    [
        (4097, 256, 4, 4, 3e-4, 1, 8),
        (256, 2048, 4, 4, 3e-4, 1, 8),
        (256, 256, 4, 3, 3e-4, 1, 8),
        (256, 256, 4, 4, float("nan"), 1, 8),
        (256, 256, 4, 4, 3e-4, 0, 8),
        (256, 256, 4, 4, 3e-4, 1, 0),
    ],
)
def test_foundation_training_config_rejects_unsafe_values(args):
    with pytest.raises(ValueError):
        MODULE.validate_training_config(*args)
