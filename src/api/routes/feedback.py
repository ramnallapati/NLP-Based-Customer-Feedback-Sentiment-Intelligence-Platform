
"""Feedback CRUD API endpoints."""

from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.api.dependencies.database import get_database_session
from src.database.models import Customer
from src.database.repositories import FeedbackRepository
from src.database.service import FeedbackPersistenceService
from src.schemas.feedback import (
    FeedbackCreate,
    FeedbackListResponse,
    FeedbackResponse,
    FeedbackUpdate,
)

router = APIRouter(
    prefix="/feedback",
    tags=["Feedback"],
)


@router.post(
    "",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create customer feedback",
)
def create_feedback(
    payload: FeedbackCreate,
    db: Session = Depends(get_database_session),
) -> FeedbackResponse:
    """Create a feedback record in PostgreSQL."""

    repository = FeedbackRepository(db)

    if payload.external_feedback_id:
        existing = repository.get_by_external_id(
            payload.external_feedback_id
        )

        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="External feedback ID already exists.",
            )

    if payload.customer_id:
        customer = db.get(Customer, payload.customer_id)

        if customer is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Customer not found.",
            )

    feedback_data = {
        "review_text": payload.review_text,
        "external_feedback_id": payload.external_feedback_id,
        "customer_id": payload.customer_id,
        "external_customer_id": payload.external_customer_id,
        "customer_name": payload.customer_name,
        "customer_email": payload.customer_email,
        "rating": payload.rating,
        "source": payload.source,
        "language": payload.language,
        "metadata": payload.metadata,
    }

    try:
        service = FeedbackPersistenceService(db)

        feedback = service.save_feedback_analysis(
            feedback_data=feedback_data,
        )

        return FeedbackResponse.model_validate(feedback)

    except IntegrityError as exc:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Feedback conflicts with an existing database record.",
        ) from exc


@router.get(
    "",
    response_model=FeedbackListResponse,
    summary="List customer feedback",
)
def list_feedback(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    rating: Decimal | None = Query(default=None, ge=1, le=5),
    source: str | None = Query(default=None, max_length=100),
    db: Session = Depends(get_database_session),
) -> FeedbackListResponse:
    """Return feedback with pagination and optional filters."""

    repository = FeedbackRepository(db)

    items, total = repository.list_paginated(
        limit=limit,
        offset=offset,
        rating=rating,
        source=source,
    )

    return FeedbackListResponse(
        items=[
            FeedbackResponse.model_validate(item)
            for item in items
        ],
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(items)) < total,
    )


@router.get(
    "/{feedback_id}",
    response_model=FeedbackResponse,
    summary="Get feedback by ID",
)
def get_feedback(
    feedback_id: UUID,
    db: Session = Depends(get_database_session),
) -> FeedbackResponse:
    """Retrieve a feedback record."""

    repository = FeedbackRepository(db)

    feedback = repository.get_by_id(feedback_id)

    if feedback is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Feedback not found.",
        )

    return FeedbackResponse.model_validate(feedback)


@router.patch(
    "/{feedback_id}",
    response_model=FeedbackResponse,
    summary="Update feedback",
)
def update_feedback(
    feedback_id: UUID,
    payload: FeedbackUpdate,
    db: Session = Depends(get_database_session),
) -> FeedbackResponse:
    """Partially update a feedback record."""

    repository = FeedbackRepository(db)

    feedback = repository.get_by_id(feedback_id)

    if feedback is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Feedback not found.",
        )

    updates = payload.model_dump(exclude_unset=True)

    new_external_id = updates.get("external_feedback_id")

    if (
        new_external_id
        and new_external_id != feedback.external_feedback_id
    ):
        existing = repository.get_by_external_id(new_external_id)

        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="External feedback ID already exists.",
            )

    try:
        feedback = repository.update(feedback, updates)

        db.commit()
        db.refresh(feedback)

        return FeedbackResponse.model_validate(feedback)

    except IntegrityError as exc:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Feedback update conflicts with an existing record.",
        ) from exc


@router.delete(
    "/{feedback_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete feedback",
)
def delete_feedback(
    feedback_id: UUID,
    db: Session = Depends(get_database_session),
) -> Response:
    """Delete feedback and its dependent prediction records."""

    repository = FeedbackRepository(db)

    feedback = repository.get_by_id(feedback_id)

    if feedback is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Feedback not found.",
        )

    try:
        repository.delete(feedback)
        db.commit()

        return Response(
            status_code=status.HTTP_204_NO_CONTENT,
        )

    except IntegrityError as exc:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Feedback could not be deleted because of a database constraint.",
        ) from exc
