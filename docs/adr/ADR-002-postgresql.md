
# ADR-002: Database Selection

Status: Accepted

## Context

The platform must persist users, feedback,
predictions, model information and analytics data.

## Decision

Use PostgreSQL.

## Reasons

- ACID transactions.
- Relational data modeling.
- JSONB support.
- Indexing.
- Referential integrity.
- Production maturity.

## Consequences

Positive:
- Reliable relational storage.
- Flexible JSON storage.
- Strong query capabilities.

Trade-offs:
- Database migrations and maintenance
  are required.
