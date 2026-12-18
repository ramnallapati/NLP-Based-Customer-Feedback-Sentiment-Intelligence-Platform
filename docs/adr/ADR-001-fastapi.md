
# ADR-001: Backend Framework Selection

Status: Accepted

## Context

The application requires a scalable REST API for
feedback ingestion, NLP inference, authentication
and analytics.

## Decision

Use FastAPI.

## Reasons

- Asynchronous request support.
- Pydantic integration.
- Automatic OpenAPI documentation.
- Dependency injection.
- Python ML ecosystem integration.
- Type annotations.

## Consequences

Positive:
- Strong API development experience.
- Automatic API documentation.
- Convenient validation.

Trade-offs:
- Developers must manage concurrency carefully.
- CPU-intensive inference should not block
  asynchronous request handling.
