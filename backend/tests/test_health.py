from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_demo_mode_without_provider() -> None:
    response = client.post("/api/v1/chat", json={"messages": [{"role": "user", "content": "Muraho Chrissy"}]})
    assert response.status_code == 200
    assert response.json()["demo_mode"] is True
    assert "demo mode" in response.json()["message"].lower()
