#!/usr/bin/env python3
"""End-to-end smoke test for the connected Chrissy AI application."""
from __future__ import annotations

import json
from io import BytesIO
from zipfile import ZipFile

from fastapi.testclient import TestClient
from app.main import app

def main() -> None:
    report: dict[str, object] = {"service": "Chrissy AI", "checks": {}}
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        report["checks"]["api_health"] = health.json()

        status = client.get("/api/v1/models/status")
        assert status.status_code == 200, status.text
        model = status.json()
        assert model["runtime"] == "chrissy-native"
        assert model["private_mode"] is True
        report["checks"]["native_model"] = {
            "trained": model["trained"],
            "configured": model["configured"],
            "message": model["message"],
        }

        chat = client.post("/api/v1/chat", json={
            "messages": [{"role": "user", "content": "Muraho Chrissy, vuga uti ndi gukora."}],
            "language": "rw",
        })
        assert chat.status_code == 200, chat.text
        chat_data = chat.json()
        assert isinstance(chat_data.get("message"), str) and chat_data["message"].strip()
        assert chat_data.get("provider") == "chrissy-native"
        report["checks"]["chat"] = {
            "provider": chat_data["provider"],
            "demo_mode": chat_data["demo_mode"],
            "output": chat_data["message"][:300],
        }

        project = client.post("/api/v1/projects/generate-zip", json={
            "name": "Chrissy Integration Test", "template": "fullstack"
        })
        assert project.status_code == 200, project.text
        assert "zip" in project.headers.get("content-type", "")
        with ZipFile(BytesIO(project.content)) as archive:
            names = archive.namelist()
            assert names, "Generated ZIP is empty"
            assert all(not name.startswith("/") and ".." not in name.split("/") for name in names)
        report["checks"]["project_generator"] = {
            "zip_bytes": len(project.content),
            "file_count": len(names),
            "sample_files": names[:8],
        }

        code = client.post("/api/v1/code/analyze", json={
            "language": "python", "code": "def add(a, b):\\n    return a + b\\n"
        })
        assert code.status_code == 200, code.text
        report["checks"]["code_analysis"] = {"http_status": code.status_code}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("CHRISSY_SMOKE_TEST=PASS")

if __name__ == "__main__":
    main()
