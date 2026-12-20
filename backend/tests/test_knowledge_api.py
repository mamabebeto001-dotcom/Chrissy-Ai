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

def register(email: str):
    result = client.post("/api/v1/auth/register", json={"email": email, "password": "strong-pass-123"})
    return {"Authorization": f"Bearer {result.json()['access_token']}"}

def test_private_document_ingestion_search_and_delete():
    headers = register("knowledge@example.com")
    uploaded = client.post("/api/v1/knowledge/documents", headers=headers, files={"file": ("notes.txt", b"Chrissy AI builds multilingual software projects with Python and React.", "text/plain")})
    assert uploaded.status_code == 201
    doc = uploaded.json()
    assert doc["chunk_count"] >= 1
    listed = client.get("/api/v1/knowledge/documents", headers=headers)
    assert listed.status_code == 200 and listed.json()[0]["id"] == doc["id"]
    results = client.post("/api/v1/knowledge/search", headers=headers, json={"query": "multilingual Python"})
    assert results.status_code == 200
    assert results.json()[0]["document_id"] == doc["id"]
    deleted = client.delete(f"/api/v1/knowledge/documents/{doc['id']}", headers=headers)
    assert deleted.status_code == 204
    assert client.get("/api/v1/knowledge/documents", headers=headers).json() == []

def test_knowledge_documents_are_isolated_between_users():
    owner = register("owner@example.com")
    other = register("other@example.com")
    created = client.post("/api/v1/knowledge/documents", headers=owner, files={"file": ("private.txt", b"Secret project notes", "text/plain")})
    doc_id = created.json()["id"]
    assert client.get("/api/v1/knowledge/documents", headers=other).json() == []
    assert client.delete(f"/api/v1/knowledge/documents/{doc_id}", headers=other).status_code == 404

def test_duplicate_document_is_rejected():
    headers = register("duplicate@example.com")
    payload = {"file": ("same.txt", b"same content", "text/plain")}
    assert client.post("/api/v1/knowledge/documents", headers=headers, files=payload).status_code == 201
    assert client.post("/api/v1/knowledge/documents", headers=headers, files=payload).status_code == 409

def test_knowledge_requires_authentication():
    assert client.get("/api/v1/knowledge/documents").status_code == 401
