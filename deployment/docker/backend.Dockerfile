
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# System dependencies required by common Python ML packages.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install the project using its existing package configuration.
COPY pyproject.toml ./
COPY README.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

# Include migrations and application configuration.
COPY alembic.ini ./
COPY migrations ./migrations
COPY configs ./configs
COPY artifacts ./artifacts

# Create a non-root application user.
RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Apply database migrations before starting FastAPI.
CMD ["sh", "-c", "alembic upgrade head && uvicorn src.api.main:app --host 0.0.0.0 --port 8000"]
