
"""Verify Phase 13 PostgreSQL connectivity and schema."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import inspect, text

from src.database.session import engine
from src.database.models import Base


EXPECTED_TABLES = {
    "users",
    "customers",
    "feedback",
    "sentiment_predictions",
    "emotion_predictions",
    "aspect_predictions",
    "topics",
    "feedback_topics",
    "model_registry",
}


def main():
    print("Checking PostgreSQL connection...")

    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1")).scalar_one()
        print(f"Database connection: OK ({result})")

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())

    print("\nExpected tables:")
    for table in sorted(EXPECTED_TABLES):
        status = "FOUND" if table in existing_tables else "MISSING"
        print(f"{table}: {status}")

    missing = EXPECTED_TABLES - existing_tables

    if missing:
        print("\nDatabase schema is incomplete.")
        print("Missing tables:", sorted(missing))
        raise SystemExit(1)

    print("\nAll Phase 13 tables are available.")
    print("SQLAlchemy metadata tables:", sorted(Base.metadata.tables))


if __name__ == "__main__":
    try:
        main()
    finally:
        engine.dispose()
