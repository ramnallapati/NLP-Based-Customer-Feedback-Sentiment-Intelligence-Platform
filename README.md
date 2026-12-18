
# NLP-Based Customer Feedback & Sentiment
# Intelligence Platform

## Overview

An enterprise-oriented NLP platform that analyzes
customer feedback using traditional machine learning,
deep learning and Transformer architectures.

## Technology Stack

- Python 3.11
- FastAPI
- Streamlit
- PostgreSQL
- SQLAlchemy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- MLflow
- Docker
- Pytest

## Core Capabilities

- Customer feedback ingestion
- Sentiment classification
- Emotion detection
- Aspect-based sentiment analysis
- Topic classification
- Business intelligence dashboard
- REST API integration
- Model evaluation and tracking

## Architecture

See:

- docs/architecture/system_architecture.mmd
- docs/architecture/data_flow.mmd


# Development Setup

## Requirements

- Python 3.11
- PostgreSQL
- Git

## Environment Setup

```bash
conda create -n ai python=3.11 -y
conda activate ai
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment Variables

Copy `.env.example` to `.env`.

Configure PostgreSQL credentials and JWT secret.

Create the database:

```sql
CREATE DATABASE customer_feedback_db;
```

## Start FastAPI

Run from the project root:

```bash
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

## Start Streamlit

Open another terminal and activate the same environment.

```bash
conda activate ai
streamlit run frontend/streamlit_app.py --server.port 8501
```

Dashboard:

http://localhost:8501

## Run Tests

```bash
pytest -v
```

## Code Quality

```bash
ruff check .
```

```bash
ruff format --check .
```

## Project Architecture

- Backend: FastAPI
- Frontend: Streamlit
- Database: PostgreSQL
- ORM: SQLAlchemy
- Configuration: Pydantic Settings
- Testing: Pytest


## Engineering Principles

- Modular architecture
- Type safety
- Reproducible experiments
- Automated testing
- Secure API development
- Versioned ML models
- Centralized logging

## Project Status

Planning and architecture documentation.
Implementation status must be verified
phase by phase.

## License

Add the appropriate project license before
public distribution.
