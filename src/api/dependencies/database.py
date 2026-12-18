"""FastAPI database dependencies."""

from collections.abc import Generator

from sqlalchemy.orm import Session

from src.database.session import get_db


def get_database_session() -> Generator[Session, None, None]:
    """Provide a database session to API endpoints."""

    yield from get_db()