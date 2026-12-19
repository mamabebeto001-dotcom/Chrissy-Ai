from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_extract_text_upload() -> None:
    response = client.post(
        "/api/v1/files/extract-text",
        files={"file": ("notes.txt", b"Muraho Chrissy", "text/plain")},
    )
    assert response.status_code == 200
    assert response.json()["text"] == "Muraho Chrissy"
    assert response.json()["characters"] == 14


def test_reject_unsupported_upload() -> None:
    response = client.post(
        "/api/v1/files/extract-text",
        files={"file": ("secret.pdf", b"%PDF-1.7", "application/pdf")},
    )
    assert response.status_code == 400
