
# ADR-005: Project Structure

Status: Accepted

## Context

The project needs modular separation of
data engineering, NLP, API, database and UI.

## Decision

Use a modular Python src-based architecture.

Required packages:

- src/api
- src/core
- src/data
- src/database
- src/preprocessing
- src/nlp
- src/schemas

## Reasons

- Separation of concerns.
- Easier testing.
- Reusable modules.
- Independent development.
- Easier maintenance.

## Consequences

All modules must follow consistent imports.

Do not create src/customer_feedback.
