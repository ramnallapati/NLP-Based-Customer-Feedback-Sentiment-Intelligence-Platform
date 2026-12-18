
from fastapi import APIRouter, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.core.config import settings
from src.core.logging import get_logger
from src.database.session import engine
from src.schemas.health import HealthResponse, ReadinessResponse

router = APIRouter(tags=["Health"])

logger = get_logger(__name__)


def check_database_connection() -> bool:
    """Check whether PostgreSQL is reachable."""

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return True

    except SQLAlchemyError:
        logger.exception("Database health check failed")
        return False


@router.get(
    "/live",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Application liveness check",
)
def liveness_check() -> HealthResponse:
    """Confirm that the API process is running."""

    return HealthResponse(
        status="healthy",
        application=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Application readiness check",
)
def readiness_check() -> ReadinessResponse:
    """Check whether the application can serve requests."""

    database_available = check_database_connection()

    if not database_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "not_ready",
                "application": settings.APP_NAME,
                "checks": {
                    "database": "unavailable",
                },
            },
        )

    return ReadinessResponse(
        status="ready",
        application=settings.APP_NAME,
        version=settings.APP_VERSION,
        checks={
            "database": "available",
        },
    )
