import pytest

from app.services.chrissy_runtime import (
    MAX_MODEL_PARAMETERS,
    NativeModelUnavailable,
    validate_checkpoint_config,
)


def checkpoint(**overrides):
    value = {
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
    value.update(overrides)
    return value


def test_valid_native_checkpoint_dimensions_are_accepted():
    dimensions = validate_checkpoint_config(checkpoint())
    assert dimensions == {"width": 256, "layers": 4, "heads": 4, "context": 256}


@pytest.mark.parametrize(
    "overrides",
    [
        {"width": 0},
        {"width": 1025},
        {"layers": 25},
        {"heads": 17},
        {"context": 4097},
        {"width": 255, "heads": 4},
        {"width": True},
        {"context": "256"},
    ],
)
def test_invalid_or_oversized_dimensions_are_rejected(overrides):
    with pytest.raises(NativeModelUnavailable):
        validate_checkpoint_config(checkpoint(**overrides))


def test_checkpoint_parameter_budget_is_enforced():
    with pytest.raises(NativeModelUnavailable, match="parameter safety limit"):
        validate_checkpoint_config(
            checkpoint(width=1024, layers=9, heads=16, context=4096)
        )


def test_non_native_checkpoint_metadata_is_rejected():
    with pytest.raises(NativeModelUnavailable, match="native ChrissyGPT policy"):
        validate_checkpoint_config(checkpoint(pretrained_source="external-model"))
