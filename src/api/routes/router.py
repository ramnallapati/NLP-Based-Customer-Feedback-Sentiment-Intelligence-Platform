"""Central API router."""

from fastapi import APIRouter

from src.api.routes.health import router as health_router
from src.api.routes.ingestion import router as ingestion_router
from src.api.routes.feedback import router as feedback_router
from src.api.routes.auth import router as auth_router
from src.api.routes.inference import router as inference_router
from src.api.routes.analytics import router as analytics_router
from src.api.routes.readiness import router as readiness_router

api_router = APIRouter()

api_router.include_router(
    health_router,
    prefix="/health",
)

api_router.include_router(
    ingestion_router,
)

api_router.include_router(
    feedback_router,
)

api_router.include_router(
    auth_router
)

api_router.include_router(inference_router)

api_router.include_router(analytics_router)

api_router.include_router(readiness_router)