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
