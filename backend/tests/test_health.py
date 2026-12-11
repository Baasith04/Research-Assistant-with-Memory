"""Tests for health endpoints and FastAPI foundation."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_health_returns_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "Research Assistant With Memory"
    assert data["version"] == "0.1.0"
    assert "timestamp" in data


def test_v1_health_returns_ok() -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "Research Assistant With Memory"
    assert data["version"] == "0.1.0"
    assert "timestamp" in data


def test_openapi_schema_is_available() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Research Assistant With Memory"
    assert "/health" in schema["paths"]
    assert "/api/v1/health" in schema["paths"]
