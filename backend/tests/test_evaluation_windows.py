from pathlib import Path
import importlib.util

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "chrissy_evaluate", ROOT / "scripts" / "evaluate_chrissy.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_evaluation_scores_every_byte_and_eos_once(tmp_path):
    corpus = tmp_path / "heldout.txt"
    corpus.write_text("abcdef", encoding="utf-8")

    dataset = MODULE.TextWindows(corpus, context=4)
    assert len(dataset) == 2
    targets = [dataset[i][1] for i in range(len(dataset))]
    flattened = torch.cat(targets)
    valid = flattened[flattened != 256]

    # Six UTF-8 bytes plus exactly one EOS; no duplicated overlap or omissions.
    assert valid.tolist() == list(b"abcdef") + [257]


def test_evaluation_last_window_is_padded_not_repeated(tmp_path):
    corpus = tmp_path / "heldout.txt"
    corpus.write_text("abcdefg", encoding="utf-8")

    dataset = MODULE.TextWindows(corpus, context=4)
    _, final_targets = dataset[1]
    assert final_targets.tolist() == [ord("f"), ord("g"), 257, 256]


def native_config(**overrides):
    config = {
        "architecture": "ChrissyGPT",
        "initialization": "random_normal",
        "pretrained_source": None,
        "tokenizer": "chrissy_utf8_byte_v1",
        "vocab_size": 258,
        "width": 256,
        "layers": 4,
        "heads": 4,
        "context": 256,
    }
    config.update(overrides)
    return config


def test_evaluation_accepts_native_safe_checkpoint_config():
    dims = MODULE.validate_evaluation_config(native_config())
    assert dims == {"width": 256, "layers": 4, "heads": 4, "context": 256}


@pytest.mark.parametrize(
    "config",
    [
        native_config(pretrained_source="third-party/model"),
        native_config(initialization="pretrained"),
        native_config(width=2048),
        native_config(width=255),
        native_config(context=8192),
        native_config(layers=25),
        native_config(heads=0),
        native_config(architecture="OtherModel"),
    ],
)
def test_evaluation_rejects_untrusted_or_unsafe_checkpoint_config(config):
    with pytest.raises(ValueError):
        MODULE.validate_evaluation_config(config)


def test_evaluation_rejects_non_object_checkpoint_config():
    with pytest.raises(ValueError, match="JSON object"):
        MODULE.validate_evaluation_config([])
