from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.project_templates import _safe_path

client = TestClient(app)


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "backend/../../outside.txt",
        "/absolute/path.txt",
        r"..\\outside.txt",
        r"C:\\Windows\\system.ini",
        "backend//main.py",
        "backend/./main.py",
        "backend/file:stream",
        "backend/with\x00null.py",
        "backend/with\nnewline.py",
    ],
)
def test_safe_project_path_rejects_unsafe_paths(path):
    with pytest.raises(ValueError, match="Unsafe project file path"):
        _safe_path(path)


def test_safe_project_path_accepts_nested_relative_path():
    assert _safe_path("backend/app/main.py") == "backend/app/main.py"


def test_fullstack_project_zip_contains_expected_files():
    response = client.post(
        "/api/v1/projects/generate-zip",
        json={"name": "Example App", "template": "fullstack"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.content.startswith(b"PK")
    assert "ExampleApp.zip" in response.headers["content-disposition"]

    with ZipFile(BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert {
            "README.md",
            "backend/app/main.py",
            "backend/requirements.txt",
            "frontend/package.json",
            "frontend/src/App.tsx",
        }.issubset(names)
        assert b'{"status": "ok"}' in archive.read("backend/app/main.py")


def test_project_generation_rejects_invalid_template():
    response = client.post(
        "/api/v1/projects/generate",
        json={"name": "Example", "template": "unknown"},
    )
    assert response.status_code == 422
