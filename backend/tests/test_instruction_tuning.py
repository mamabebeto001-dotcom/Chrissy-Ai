from pathlib import Path
import importlib.util

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "chrissy_instruction_tune", ROOT / "scripts" / "instruction_tune.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(language, text):
    return {
        "language": language,
        "input": text,
        "target": "Igisubizo kigufi.",
    }


def test_instruction_blocks_are_fixed_length_and_batchable():
    dataset = MODULE.InstructionBlocks(
        [row("rw", "Muraho"), row("en", "Explain a complicated idea in detail.")],
        context=32,
    )
    batches = list(DataLoader(dataset, batch_size=2))

    assert batches
    x, y = batches[0]
    assert x.shape == y.shape == (2, 32)
    assert torch.all((x >= 0) & (x < MODULE.VOCAB_SIZE))
    assert torch.all((y >= 0) & (y < MODULE.VOCAB_SIZE))


def test_instruction_padding_is_masked_from_training_targets():
    dataset = MODULE.InstructionBlocks([row("rw", "Hi")], context=64)
    x, y = dataset[0]

    assert x.shape == y.shape == (64,)
    assert 256 in y.tolist()
    assert y.tolist().count(257) == 1


def test_instruction_context_must_allow_next_token_pairs():
    with pytest.raises(ValueError, match="at least 2"):
        MODULE.InstructionBlocks([row("rw", "Hi")], context=1)
