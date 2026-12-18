
"""Analytics API endpoints."""

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.api.dependencies.authentication import require_roles
from src.api.dependencies.database import get_database_session
from src.database.models import User
from src.schemas.analytics import (
    AnalyticsOverviewResponse,
    DistributionResponse,
    TrendsResponse,
)
from src.services.analytics import AnalyticsService


router = APIRouter(
    prefix="/analytics",
    tags=["Analytics"],
)

analytics_access = require_roles("analyst", "admin")


def validate_date_range(
    start_date: date | None,
    end_date: date | None,
) -> None:
    """Reject invalid date ranges."""

    if (
        start_date is not None
        and end_date is not None
        and start_date > end_date
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_date cannot be later than end_date.",
        )


@router.get(
    "/overview",
    response_model=AnalyticsOverviewResponse,
)
def get_analytics_overview(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_database_session),
    current_user: User = Depends(analytics_access),
):
    """Get total feedback and prediction statistics."""

    validate_date_range(start_date, end_date)

    service = AnalyticsService(db)

    return service.overview(
        start_date=start_date,
        end_date=end_date,
    )


@router.get(
    "/sentiment",
    response_model=DistributionResponse,
)
def get_sentiment_analytics(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_database_session),
    current_user: User = Depends(analytics_access),
):
    """Get sentiment distribution."""

    validate_date_range(start_date, end_date)

    service = AnalyticsService(db)

    return service.sentiment_distribution(
        start_date=start_date,
        end_date=end_date,
    )


@router.get(
    "/emotions",
    response_model=DistributionResponse,
)
def get_emotion_analytics(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_database_session),
    current_user: User = Depends(analytics_access),
):
    """Get emotion distribution."""

    validate_date_range(start_date, end_date)

    service = AnalyticsService(db)

    return service.emotion_distribution(
        start_date=start_date,
        end_date=end_date,
    )


@router.get(
    "/topics",
    response_model=DistributionResponse,
)
def get_topic_analytics(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_database_session),
    current_user: User = Depends(analytics_access),
):
    """Get topic distribution."""

    validate_date_range(start_date, end_date)

    service = AnalyticsService(db)

    return service.topic_distribution(
        start_date=start_date,
        end_date=end_date,
    )


@router.get(
    "/trends",
    response_model=TrendsResponse,
)
def get_feedback_trends(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_database_session),
    current_user: User = Depends(analytics_access),
):
    """Get daily feedback volume."""

    validate_date_range(start_date, end_date)

    service = AnalyticsService(db)

    return service.feedback_trends(
        start_date=start_date,
        end_date=end_date,
    )
