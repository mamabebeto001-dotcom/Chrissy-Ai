from fastapi.testclient import TestClient
from app.main import app

client=TestClient(app)

def test_model_status_reports_native_model_not_trained_without_checkpoint():
    response=client.get("/api/v1/models/status")
    assert response.status_code==200
    body=response.json()
    assert body["runtime"]=="chrissy-native"
    assert body["private_mode"] is True
    assert body["trained"] is False
    assert "No third-party model" in body["message"]

def test_model_status_never_reports_external_provider_configuration():
    response=client.get("/api/v1/models/status")
    body=response.json()
    assert "available_models" not in body
    assert body["runtime"]=="chrissy-native"
