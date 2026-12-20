from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app

client = TestClient(app)


def test_model_status_reports_unconfigured_local_model(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_base_url", "")
    monkeypatch.setattr(settings, "ai_model", "")
    monkeypatch.setattr(settings, "private_ai_mode", True)
    response = client.get("/api/v1/models/status")
    assert response.status_code == 200
    assert response.json()["private_mode"] is True
    assert response.json()["configured"] is False


def test_model_status_does_not_expose_api_key(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "ai_base_url", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "ai_model", "llama3.2")
    monkeypatch.setattr(settings, "ai_api_key", "secret-value")
    with patch("app.api.routes.models.httpx.AsyncClient") as client_cls:
        client_instance = client_cls.return_value.__aenter__.return_value
        client_instance.get = AsyncMock(return_value=type("Response", (), {
            "raise_for_status": lambda self: None,
            "json": lambda self: {"models": [{"name": "llama3.2:latest"}]},
        })())
        response = client.get("/api/v1/models/status")
    assert response.status_code == 200
    assert response.json()["reachable"] is True
    assert "secret-value" not in response.text
