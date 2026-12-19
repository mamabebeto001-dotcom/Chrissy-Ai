from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from app.api.deps import get_db
from app.db.database import Base
from app.main import app

engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestingSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def override_db():
    db = TestingSession()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_db
client = TestClient(app)


def setup_function():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def test_register_login_and_get_current_user():
    response = client.post("/api/v1/auth/register", json={"email": "one@example.com", "password": "strong-pass-123"})
    assert response.status_code == 201
    token = response.json()["access_token"]
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "one@example.com"

    login = client.post("/api/v1/auth/login", json={"email": "one@example.com", "password": "strong-pass-123"})
    assert login.status_code == 200
    assert login.json()["token_type"] == "bearer"


def test_conversations_are_private_to_their_owner():
    first = client.post("/api/v1/auth/register", json={"email": "first@example.com", "password": "strong-pass-123"}).json()
    second = client.post("/api/v1/auth/register", json={"email": "second@example.com", "password": "strong-pass-456"}).json()
    first_headers = {"Authorization": f"Bearer {first['access_token']}"}
    second_headers = {"Authorization": f"Bearer {second['access_token']}"}

    created = client.post("/api/v1/conversations", json={"title": "Private chat"}, headers=first_headers)
    assert created.status_code == 201
    conversation_id = created.json()["id"]
    saved = client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"role": "user", "content": "Muraho Chrissy"},
        headers=first_headers,
    )
    assert saved.status_code == 201
    assert saved.json()["content"] == "Muraho Chrissy"

    forbidden = client.get(f"/api/v1/conversations/{conversation_id}", headers=second_headers)
    assert forbidden.status_code == 404
    assert client.get("/api/v1/conversations").status_code == 401
