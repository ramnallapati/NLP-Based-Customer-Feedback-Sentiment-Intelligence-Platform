
# API Specification

Base URL:
http://127.0.0.1:8000/api/v1

API Framework: FastAPI

## Authentication

POST /auth/register

POST /auth/login

POST /auth/refresh

GET /auth/me

## Feedback

POST /feedback/

GET /feedback/

GET /feedback/{feedback_id}

DELETE /feedback/{feedback_id}

## Data Ingestion

POST /ingestion/upload

GET /ingestion/jobs/{job_id}

GET /ingestion/jobs/{job_id}/errors

## Sentiment Analysis

POST /sentiment/predict

POST /sentiment/batch-predict

GET /sentiment/{feedback_id}

## Emotion Detection

POST /emotion/predict

## Aspect-Based Sentiment

POST /aspects/predict

## Topic Classification

POST /topics/predict

## Analytics

GET /analytics/overview

GET /analytics/sentiment-distribution

GET /analytics/sentiment-trends

GET /analytics/emotion-distribution

GET /analytics/top-complaints

## Model Management

GET /models/

GET /models/{model_id}

GET /models/compare

## System Health

GET /health

GET /health/ready

GET /health/live

## API Standards

- REST principles.
- JSON request and response.
- Pydantic validation.
- Consistent HTTP status codes.
- Centralized exception handling.
- JWT authorization.
- API versioning.
- Pagination for list endpoints.
- Request correlation IDs.

Note:
These are planned API contracts. Actual routes,
schemas and authorization rules will be implemented
and tested during backend development.
