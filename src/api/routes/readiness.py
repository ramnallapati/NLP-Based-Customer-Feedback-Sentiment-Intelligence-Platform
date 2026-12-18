
"""Application liveness and database readiness endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.dependencies.database import get_database_session

router = APIRouter(
    prefix="/system",
    tags=["System Monitoring"],
)


@router.get("/live")
def liveness_check():
    """Confirm that the API process is responding."""
    return {
        "status": "alive",
        "service": "customer-feedback-api",
    }


@router.get("/ready")
def readiness_check(
    db: Session = Depends(get_database_session),
):
    """Confirm that the application can access its database."""
    try:
        db.execute(text("SELECT 1"))
        return {
            "status": "ready",
            "database": "connected",
            "service": "customer-feedback-api",
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "not_ready",
                "database": "unavailable",
            },
        ) from exc
