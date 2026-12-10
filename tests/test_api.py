"""Tests for FastAPI endpoints and error handling."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_frontend_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "LexRAG" in res.text


def test_health_and_documents_endpoints():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["embedding_dimension"] == 768
    assert data["child_chunks_indexed"] > 0
    assert data["documents_count"] == 3

    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    docs = docs_res.json()
    assert len(docs) == 3
    names = {d["document_name"] for d in docs}
    assert names == {"BNS2023.pdf", "bsa2023.pdf", "Constitution.pdf"}


def test_empty_query_rejected():
    res = client.post("/api/query", json={"query": ""})
    assert res.status_code == 422

    res_ws = client.post("/api/query", json={"query": "   "})
    assert res_ws.status_code == 400
