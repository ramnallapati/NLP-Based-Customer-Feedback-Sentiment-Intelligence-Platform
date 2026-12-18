"""FastAPI application entry point."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from fastapi.encoders import jsonable_encoder

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from src.api.routes.router import api_router
from src.core.config import settings
from src.core.exceptions import ApplicationException
from src.core.logging import get_logger, setup_logging
from src.monitoring.observability import ObservabilityMiddleware
from src.api.routes.readiness import router as readiness_router

setup_logging()

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown."""

    logger.info(
        "Starting application: %s version %s",
        settings.APP_NAME,
        settings.APP_VERSION,
    )

    yield

    logger.info("Shutting down application")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Enterprise NLP Customer Feedback and "
        "Sentiment Intelligence Platform API"
    ),
    docs_url="/docs" if not settings.is_production else None,
    redoc_url="/redoc" if not settings.is_production else None,
    openapi_url="/openapi.json" if not settings.is_production else None,
    lifespan=lifespan,
)


@app.exception_handler(ApplicationException)
async def application_exception_handler(
    request: Request,
    exc: ApplicationException,
) -> JSONResponse:
    logger.warning(
        "Application exception: %s | Path: %s",
        exc.error_code,
        request.url.path,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.error_code,
            "message": exc.message,
            "details": exc.details,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    logger.warning(
        "Request validation failed: %s",
        request.url.path,
    )

    return JSONResponse(
    status_code=422,
    content={
        "detail": jsonable_encoder(
            exc.errors(),
            custom_encoder={
                ValueError: str,
            },
        )
    },
)


@app.exception_handler(SQLAlchemyError)
async def database_exception_handler(
    request: Request,
    exc: SQLAlchemyError,
) -> JSONResponse:
    logger.exception(
        "Unhandled database error on %s",
        request.url.path,
    )

    return JSONResponse(
        status_code=503,
        content={
            "error": "DATABASE_ERROR",
            "message": "A database operation could not be completed",
        },
    )


@app.get("/", tags=["Root"])
def root() -> dict[str, str]:
    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "documentation": "/docs",
    }


app.include_router(
    api_router,
    prefix="/api/v1",
)

app.middleware(ObservabilityMiddleware)