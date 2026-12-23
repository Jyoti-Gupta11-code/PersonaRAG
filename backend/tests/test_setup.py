from fastapi.testclient import TestClient

from app.config import BACKEND_DIR, Settings
from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Personal RAG Chatbot API"}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_relative_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHROMA_DB_PATH", "data")
    assert Settings(_env_file=None).chroma_db_path == BACKEND_DIR / "data"
