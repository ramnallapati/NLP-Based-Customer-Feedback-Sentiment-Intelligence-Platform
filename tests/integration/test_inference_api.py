
"""Integration tests for NLP inference endpoints."""

import os

os.environ.setdefault(
    "JWT_SECRET_KEY",
    "test-only-secret-key-with-at-least-32-characters",
)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.dependencies.database import get_database_session
from src.api.main import app
from src.database.models import Base
import src.database.models  # Ensure all ORM models are registered


@pytest.fixture
def inference_client():
    test_engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    Base.metadata.create_all(bind=test_engine)

    def override_database_session():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_database_session] = (
        override_database_session
    )

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


def create_analyst_and_token(client):
    registration = client.post(
        "/api/v1/auth/register",
        json={
            "email": "inference@example.com",
            "password": "SecurePassword123",
            "full_name": "Inference Analyst",
        },
    )

    assert registration.status_code == 201

    login = client.post(
        "/api/v1/auth/login",
        json={
            "email": "inference@example.com",
            "password": "SecurePassword123",
        },
    )

    assert login.status_code == 200

    token = login.json()["token"]["access_token"]

    return {"Authorization": f"Bearer {token}"}


def test_inference_requires_authentication(inference_client):
    response = inference_client.post(
        "/api/v1/inference/sentiment",
        json={"text": "Excellent product."},
    )

    assert response.status_code == 401


def test_inference_rejects_empty_text(inference_client):
    headers = create_analyst_and_token(inference_client)

    response = inference_client.post(
        "/api/v1/inference/sentiment",
        json={"text": ""},
        headers=headers,
    )

    assert response.status_code == 422


def test_inference_rejects_unsupported_task(inference_client):
    headers = create_analyst_and_token(inference_client)

    response = inference_client.post(
        "/api/v1/inference/unknown",
        json={"text": "Excellent product."},
        headers=headers,
    )

    assert response.status_code == 422


def test_inference_returns_503_when_model_is_not_registered(
    inference_client,
):
    headers = create_analyst_and_token(inference_client)

    response = inference_client.post(
        "/api/v1/inference/sentiment",
        json={"text": "Excellent product."},
        headers=headers,
    )

    assert response.status_code == 503
    assert "No active registered model" in response.json()["detail"]
