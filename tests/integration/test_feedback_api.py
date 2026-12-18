
"""Integration tests for feedback CRUD API."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.main import app
from src.api.dependencies.database import get_database_session
from src.database.session import Base

# Import models so all tables are registered with Base.metadata.
from src.database import models  # noqa: F401


@pytest.fixture
def feedback_client():
    """Create an isolated SQLite database for feedback API tests."""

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
    app.dependency_overrides[get_database_session] = override_database_session

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


def test_feedback_crud_lifecycle(feedback_client):
    """Test creating, listing, retrieving, updating, and deleting feedback."""

    client = feedback_client

    # 1. Create feedback.
    create_response = client.post(
        "/api/v1/feedback",
        json={
            "review_text": "Excellent product and fast delivery.",
            "rating": 4.5,
            "source": "website",
            "language": "en",
            "external_feedback_id": "TEST-FEEDBACK-001",
        },
    )

    assert create_response.status_code == 201

    created = create_response.json()
    feedback_id = created["id"]

    assert created["review_text"] == "Excellent product and fast delivery."
    assert created["external_feedback_id"] == "TEST-FEEDBACK-001"

    # 2. List feedback.
    list_response = client.get("/api/v1/feedback")

    assert list_response.status_code == 200

    listed = list_response.json()

    assert listed["total"] == 1
    assert len(listed["items"]) == 1
    assert listed["items"][0]["id"] == feedback_id

    # 3. Retrieve feedback by ID.
    get_response = client.get(f"/api/v1/feedback/{feedback_id}")

    assert get_response.status_code == 200
    assert get_response.json()["id"] == feedback_id

    # 4. Update feedback.
    update_response = client.patch(
        f"/api/v1/feedback/{feedback_id}",
        json={
            "review_text": "Updated review: excellent product.",
            "rating": 5.0,
        },
    )

    assert update_response.status_code == 200

    updated = update_response.json()

    assert updated["review_text"] == "Updated review: excellent product."
    assert float(updated["rating"]) == 5.0

    # 5. Delete feedback.
    delete_response = client.delete(
        f"/api/v1/feedback/{feedback_id}"
    )

    assert delete_response.status_code == 204

    # 6. Verify deleted feedback cannot be retrieved.
    missing_response = client.get(
        f"/api/v1/feedback/{feedback_id}"
    )

    assert missing_response.status_code == 404


def test_feedback_duplicate_external_id_returns_conflict(feedback_client):
    """Duplicate external feedback IDs must return HTTP 409."""

    client = feedback_client

    payload = {
        "review_text": "First customer review.",
        "external_feedback_id": "DUPLICATE-001",
    }

    first_response = client.post("/api/v1/feedback", json=payload)
    second_response = client.post("/api/v1/feedback", json=payload)

    assert first_response.status_code == 201
    assert second_response.status_code == 409


def test_get_nonexistent_feedback_returns_not_found(feedback_client):
    """Unknown feedback IDs must return HTTP 404."""

    response = feedback_client.get(
        "/api/v1/feedback/00000000-0000-0000-0000-000000000001"
    )

    assert response.status_code == 404




def test_create_feedback_rejects_empty_review(feedback_client):
    """Empty review text must be rejected."""

    response = feedback_client.post(
        "/api/v1/feedback",
        json={"review_text": "   "},
    )

    assert response.status_code == 422


def test_create_feedback_rejects_invalid_rating(feedback_client):
    """Ratings outside the supported range must be rejected."""

    response = feedback_client.post(
        "/api/v1/feedback",
        json={
            "review_text": "Good product.",
            "rating": 6,
        },
    )

    assert response.status_code == 422


def test_get_feedback_rejects_invalid_uuid(feedback_client):
    """Malformed feedback UUIDs must be rejected."""

    response = feedback_client.get(
        "/api/v1/feedback/not-a-valid-uuid"
    )

    assert response.status_code == 422


def test_update_feedback_rejects_empty_payload(feedback_client):
    """An update without fields must be rejected."""

    create_response = feedback_client.post(
        "/api/v1/feedback",
        json={"review_text": "Original review."},
    )

    assert create_response.status_code == 201

    feedback_id = create_response.json()["id"]

    response = feedback_client.patch(
        f"/api/v1/feedback/{feedback_id}",
        json={},
    )

    assert response.status_code == 422


def test_create_feedback_rejects_nonexistent_customer(feedback_client):
    """Unknown customer IDs must return HTTP 404."""

    response = feedback_client.post(
        "/api/v1/feedback",
        json={
            "review_text": "Customer review.",
            "customer_id": "00000000-0000-0000-0000-000000000001",
        },
    )

    assert response.status_code == 404


def test_feedback_pagination_and_filters(feedback_client):
    """Pagination and rating/source filters must work."""

    client = feedback_client

    records = [
        {
            "review_text": "Excellent product.",
            "rating": 5,
            "source": "website",
        },
        {
            "review_text": "Average product.",
            "rating": 3,
            "source": "mobile",
        },
        {
            "review_text": "Very good product.",
            "rating": 5,
            "source": "website",
        },
    ]

    for record in records:
        response = client.post("/api/v1/feedback", json=record)
        assert response.status_code == 201

    # Pagination: retrieve only one record.
    page_response = client.get(
        "/api/v1/feedback",
        params={"limit": 1, "offset": 0},
    )

    assert page_response.status_code == 200

    page = page_response.json()

    assert page["total"] == 3
    assert len(page["items"]) == 1
    assert page["has_more"] is True

    # Filter by rating.
    rating_response = client.get(
        "/api/v1/feedback",
        params={"rating": 5},
    )

    assert rating_response.status_code == 200

    rating_data = rating_response.json()

    assert rating_data["total"] == 2
    assert all(float(item["rating"]) == 5.0 for item in rating_data["items"])

    # Filter by source.
    source_response = client.get(
        "/api/v1/feedback",
        params={"source": "mobile"},
    )

    assert source_response.status_code == 200

    source_data = source_response.json()

    assert source_data["total"] == 1
    assert source_data["items"][0]["source"] == "mobile"
