from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.api.deps import get_db
from app.main import app


client = TestClient(app)


def test_readiness_returns_ready_when_database_query_succeeds():
    class HealthyDatabase:
        def execute(self, statement):
            return 1

    def override_db():
        yield HealthyDatabase()

    app.dependency_overrides[get_db] = override_db
    try:
        response = client.get("/health/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_readiness_returns_503_when_database_is_unavailable():
    class UnhealthyDatabase:
        def execute(self, statement):
            raise OperationalError("SELECT 1", {}, Exception("database unavailable"))

    def override_db():
        yield UnhealthyDatabase()

    app.dependency_overrides[get_db] = override_db
    try:
        response = client.get("/health/ready")
        assert response.status_code == 503
        assert response.json()["detail"] == "Database is not ready"
    finally:
        app.dependency_overrides.pop(get_db, None)
