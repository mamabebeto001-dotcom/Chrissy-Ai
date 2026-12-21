import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "chrissy_model", ROOT / "ai-engine" / "chrissy_model.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_byte_tokenizer_round_trips_multilingual_utf8():
    text = "Muraho! こんにちは مرحبا"
    assert MODULE.decode(MODULE.encode(text)) == text


def test_model_logits_have_expected_vocabulary_dimension():
    model = MODULE.ChrissyGPT(width=16, layers=1, heads=4, context=8)
    tokens = torch.tensor([[1, 2, 3, 4]])
    assert model(tokens).shape == (1, 4, MODULE.VOCAB_SIZE)


def test_future_tokens_cannot_change_previous_logits():
    torch.manual_seed(7)
    model = MODULE.ChrissyGPT(width=16, layers=1, heads=4, context=8)
    model.eval()
    first = torch.tensor([[10, 11, 12, 13]])
    changed_future = torch.tensor([[10, 11, 99, 100]])
    with torch.no_grad():
        logits_a = model(first)
        logits_b = model(changed_future)
    assert torch.allclose(logits_a[:, :2], logits_b[:, :2], atol=1e-6, rtol=1e-6)
