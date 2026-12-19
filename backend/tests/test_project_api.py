from io import BytesIO
from zipfile import ZipFile

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_fullstack_project_zip_contains_frontend_and_backend():
    response = client.post(
        "/api/v1/projects/generate-zip",
        json={"name": "Chrissy Demo", "template": "fullstack"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/zip")
    with ZipFile(BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert "backend/app/main.py" in names
        assert "frontend/src/App.tsx" in names
        assert "README.md" in names


def test_unknown_project_template_is_rejected():
    response = client.post(
        "/api/v1/projects/generate-zip",
        json={"name": "Demo", "template": "unknown"},
    )
    assert response.status_code == 422
