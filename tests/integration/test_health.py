
from fastapi import status

from src.api.routes import health


def test_root_endpoint(client) -> None:
    response = client.get("/")

    assert response.status_code == status.HTTP_200_OK

    data = response.json()

    assert data["status"] == "running"
    assert data["version"] == "1.0.0"


def test_liveness_endpoint(client) -> None:
    response = client.get("/api/v1/health/live")

    assert response.status_code == status.HTTP_200_OK

    data = response.json()

    assert data["status"] == "healthy"
    assert "application" in data
    assert "timestamp" in data


def test_readiness_endpoint_success(client, monkeypatch) -> None:
    monkeypatch.setattr(
        health,
        "check_database_connection",
        lambda: True,
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == status.HTTP_200_OK

    data = response.json()

    assert data["status"] == "ready"
    assert data["checks"]["database"] == "available"


def test_readiness_endpoint_database_failure(
    client,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        health,
        "check_database_connection",
        lambda: False,
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE

    data = response.json()

    assert data["detail"]["status"] == "not_ready"
    assert data["detail"]["checks"]["database"] == "unavailable"
