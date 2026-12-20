import pytest

from app.core.config import Settings
from app.schemas.chat import ChatRequest
from app.services.ai import AIProviderError, _validate_provider_url


def test_private_ai_accepts_loopback_model_server():
    _validate_provider_url("http://127.0.0.1:11434/v1", private_mode=True)
    _validate_provider_url("http://localhost:11434/v1", private_mode=True)


def test_private_ai_rejects_remote_model_server():
    with pytest.raises(AIProviderError, match="Private AI mode"):
        _validate_provider_url("https://api.example.com/v1", private_mode=True)


def test_remote_model_server_requires_explicit_opt_out():
    _validate_provider_url("https://api.example.com/v1", private_mode=False)


def test_private_ai_is_enabled_by_default():
    assert Settings().private_ai_mode is True
