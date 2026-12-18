# NLP-Based Customer Feedback & Sentiment Intelligence Platform
## Complete 20-Phase Project Documentation

**Project directory:** `NLP_Customer_Feedback_Intelligence`  
**Runtime:** Python 3.11.17, Windows/Conda environment `(ai)`  
**Backend:** FastAPI  
**Frontend:** Streamlit  
**Database:** PostgreSQL + SQLAlchemy + Alembic  
**NLP strategy:** Traditional machine learning + Transformers  
**Architecture style:** Layered modular monolith, exposed through HTTP APIs  
**Documentation purpose:** Explain each phase, its purpose, architecture, inputs, processing, outputs, and current verification status.

---

# 1. Project overview

The platform turns raw customer reviews and feedback into structured customer-intelligence data. It supports sentiment classification, emotion classification, topic classification, aspect-related sentiment, persistence of feedback and predictions, authenticated API access, analytics, and a Streamlit dashboard.

The system is designed as a modular monolith rather than a collection of independently deployed microservices. The API, business services, NLP inference components, data access layer, and database are separated into modules, but they are maintained in one Python application. This keeps development and deployment manageable while preserving clear boundaries.

## 1.1 Business problem

Customer feedback is often stored as unstructured text across review exports and other sources. Reading it manually does not scale well and makes it difficult to answer questions such as:

- Are customers generally satisfied or dissatisfied?
- Which emotions are present in feedback?
- Which subjects are customers discussing?
- Which product or service aspects receive positive or negative comments?
- Are feedback volumes or sentiment distributions changing over time?
- Which predictions need human review?

The platform applies NLP models to convert text into structured predictions and exposes those results through APIs and analytics.

## 1.2 Main capabilities

1. Load and inspect customer-feedback datasets.
2. Validate and standardize raw records.
3. Clean and normalize review text.
4. Generate NLP features such as TF-IDF representations.
5. Train traditional ML and transformer-based models.
6. Evaluate models using held-out data and task-appropriate metrics.
7. Audit model errors, label quality, and class imbalance.
8. Store users, customers, feedback, models, and predictions in PostgreSQL.
9. Expose feedback, authentication, inference, and analytics endpoints through FastAPI.
10. Present analytics through Streamlit.
11. Package services using Docker and automate checks using GitHub Actions.
12. Add operational health checks, request logging, and smoke tests.

## 1.3 High-level architecture

```text
                    DATA SOURCES
       CSV / Excel / review exports / future APIs
                         |
                         v
              INGESTION AND VALIDATION
       Load -> map columns -> validate -> profile
                         |
                         v
                 RAW / INTERIM DATA
                         |
                         v
              NLP PREPROCESSING
       normalize -> clean -> deduplicate -> split
                         |
                         v
              FEATURE ENGINEERING
        TF-IDF / tokenization / transformer inputs
                         |
                         v
                 MODEL PIPELINES
       +-----------------+--------------------+
       |                 |                    |
       v                 v                    v
   Sentiment          Emotion               Topic
   classifier         classifier          classifier
       |                 |                    |
       +-----------------+--------------------+
                         |
                         v
             ASPECT / PREDICTION OUTPUTS
                         |
                         v
                 MODEL EVALUATION
       metrics -> error analysis -> quality audit
                         |
                         v
              MODEL / ARTIFACT REGISTRY
                         |
                         v
                   FASTAPI LAYER
       Auth | Feedback | Inference | Analytics
                         |
                         v
                  SERVICE LAYER
        validation | prediction | persistence | query
                         |
                         v
                 REPOSITORY / ORM
                         |
                         v
                    POSTGRESQL
       users | customers | feedback | predictions
       topics | model registry | relationships
                         |
                         v
                 STREAMLIT FRONTEND
       login -> dashboard -> charts -> date filters
```

The diagram describes logical data flow. Some parts are implemented and tested, while other parts remain to be verified as listed in the phase status sections below.

## 1.4 Repository and import conventions

The project root is:

```text
C:\Users\prasa\Desktop\project-1\project-2\NLP_Customer_Feedback_Intelligence
```

Python application imports use the `src.*` namespace, for example:

```python
from src.core.config import settings
from src.database.session import get_db
```

Do not mix these with imports such as `from data...` or `from database...`. For scripts executed from the `scripts` directory, the project root must be added to `sys.path` before importing `src.*`:

```python
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
```

This convention addresses the earlier `ModuleNotFoundError: No module named 'src'` and `No module named 'data'` problems when scripts were run directly.

---

# 2. Phase-by-phase documentation

## Phase 1 — Requirements, scope, and architecture design

### Objective
Define what the platform must do before implementing the application.

### What was done
- Established the project name and business purpose.
- Chose FastAPI for the backend, Streamlit for the dashboard, and PostgreSQL for persistence.
- Chose a combined Traditional ML + Transformers NLP strategy.
- Defined the major layers: ingestion, validation, preprocessing, feature engineering, model training, evaluation, persistence, API, and dashboard.
- Planned requirements, architecture diagrams, data flow, design decisions, and project structure.

### Architecture
This phase is a design phase, not a runtime service. It establishes boundaries and contracts between later phases. Data is expected to move from source files through data preparation and model pipelines, then into persistence and API/dashboard layers.

### Inputs
- Business problem and customer-feedback use cases.
- Expected feedback sources and data fields.
- Functional and non-functional requirements.
- Technology and deployment constraints.

### Outputs
- Requirements and scope documents.
- High-level architecture and data-flow diagrams.
- Design decisions and proposed repository structure.
- Phase roadmap.

### Verification status
Planning documents and architecture were supplied. This phase does not have executable application tests.

---

## Phase 2 — Application foundation and shared infrastructure

### Objective
Create the reusable Python application foundation used by later phases.

### What was done
The foundation included configuration, environment-variable handling, logging, shared exceptions, database connection/session setup, FastAPI application startup, initial health routes, Streamlit foundation, test configuration, and project tooling.

Important areas included:
- `src/core/config.py` for application settings.
- Logging configuration and shared exception definitions.
- `src/database/session.py` for SQLAlchemy engine/session management.
- `src/api/main.py` for FastAPI application creation and API routing.
- Initial health endpoints.
- `pyproject.toml` for package and development-tool configuration.
- Frontend startup foundation.

### Architecture
Configuration and logging are shared infrastructure. API routes receive dependencies rather than constructing database connections themselves. The database session module owns engine/session creation. FastAPI assembles routers and middleware at application startup.

```text
Environment variables / YAML
            |
            v
      Core settings
       /       \
      v         v
   Logging   Database session
                |
                v
          FastAPI dependencies
                |
                v
            API routes
```

### Inputs
- `.env` values and YAML configuration.
- Python dependency definitions.
- Database connection string.
- Application settings.

### Outputs
- Importable Python application package.
- FastAPI app and initial health endpoints.
- SQLAlchemy engine/session factory.
- Logging and exception infrastructure.
- Streamlit starter application.
- Test and lint configuration.

### Verification status
The user explicitly confirmed the Phase 2 foundation. Later project execution used Python 3.11.17 in the `(ai)` environment.

---

## Phase 3 — Dataset loading, standardization, validation, and profiling

### Objective
Build a repeatable data-understanding and validation layer before model training.

### What was done
The supplied components included:
- Dataset loading and registration.
- Column alias mapping and canonical schema standardization.
- Deterministic feedback identifiers.
- Dataset validation without silently modifying the original source.
- Dataset profiling and text analysis.
- Scripts for inspection, validation, and profiling.
- Reports and exploratory charts.

The raw Amazon review dataset was used during this work. The known path was `data/raw/amazon_reviews.csv`.

### Architecture

```text
Raw CSV / Excel
      |
      v
DatasetLoader
      |
      v
Column mapping / canonical schema
      |
      +------> Original raw data preserved
      |
      v
DatasetValidator
      |
      +------> Validation issues / rejected records
      |
      v
DatasetProfiler + TextAnalyzer
      |
      +------> Profile reports
      +------> EDA charts
      +------> Profiled interim dataset
```

### Inputs
- Raw review file, such as `data/raw/amazon_reviews.csv`.
- Dataset configuration and column aliases.
- Expected schema and validation rules.

### Outputs
Planned output paths included:
- `data/reports/dataset_profile.json`
- `data/reports/validation_report.json`
- `data/interim/customer_feedback_profiled.parquet`
- `artifacts/eda/` charts.

The exact set of generated files depends on which scripts were run successfully.

### Verification status
Code and tests were supplied. The project encountered script import-path problems, which led to standardizing on `src.*` imports and inserting the project root into `sys.path` for scripts. Do not assume every profiling output exists unless checked in the working directory.

---

## Phase 4 — Data ingestion and validation pipeline

### Objective
Turn the dataset-loading foundation into a repeatable ingestion entrypoint.

### What was done
An ingestion runner was provided as:

```text
scripts/run_ingestion.py
```

The intended pipeline loads the source dataset, maps it into the platform's standard feedback schema, validates records, and produces ingestion/validation outputs for subsequent preprocessing.

### Architecture

```text
Source dataset
      |
      v
Ingestion runner
      |
      v
Dataset loader
      |
      v
Schema standardization
      |
      v
Validation and quality checks
      |
      +------> Valid records for next phase
      +------> Validation report / rejected records
```

### Inputs
- Raw customer-review dataset.
- Dataset configuration.
- Required fields and validation rules.

### Outputs
- Standardized feedback records.
- Validation results.
- Ingestion summary and rejected/invalid record information, where configured.

### Verification status
The phase entrypoint was identified in the implementation history, but a definitive successful Phase 4 run output was not retained in the available record. Verify generated files before treating the complete ingestion pipeline as production-validated.

---

## Phase 5 — Text cleaning and NLP preprocessing

### Objective
Convert raw customer text into consistent model-ready text while preserving useful meaning.

### What was done
A preprocessing entrypoint was supplied:

```text
scripts/preprocess_dataset.py
```

The phase was intended to normalize and clean feedback text and prepare consistent records for feature engineering and model training.

### Architecture

```text
Standardized feedback
         |
         v
Text normalization
         |
         v
Cleaning / noise handling
         |
         v
Duplicate and invalid-text handling
         |
         v
Prepared feedback dataset
```

Typical preprocessing concerns include missing text, whitespace, casing, URLs, HTML/noise, duplicate records, and text that becomes empty after cleaning. The exact transformations must follow the project's configured preprocessing pipeline; transformations should not be assumed if they are not present in the code.

### Inputs
- Standardized feedback records from Phase 4.
- Text field and preprocessing configuration.

### Outputs
- Cleaned/normalized text.
- Prepared dataset for feature engineering.
- Processing statistics and quality information, where generated.

### Verification status
A preprocessing runner was supplied. The detailed final output filenames and successful execution evidence are not fully captured in the available history.

---

## Phase 6 — Exploratory NLP and feature engineering

### Objective
Explore text characteristics and convert feedback text into numeric features usable by ML models.

### What was done
A Phase 6 runner was supplied:

```text
scripts/run_phase6.py
```

A confirmed model artifact later inspected in the project was:

```text
artifacts/features/phase6/tfidf_vectorizer.joblib
```

The vectorizer contains 20,000 input features. It is used with the Phase 9 sentiment Logistic Regression model.

### Architecture

```text
Clean feedback text
        |
        v
Text exploration / statistics
        |
        v
Train-fitted TF-IDF vectorizer
        |
        v
Sparse numeric feature matrix
        |
        +------> Feature/vectorizer artifact
        |
        v
Traditional ML training
```

TF-IDF assigns weights to terms based on their importance within a document and across the corpus. The vectorizer must be fitted on training data and then reused unchanged for validation, test, and inference data to prevent data leakage and feature mismatch.

### Inputs
- Cleaned feedback text.
- Training split.
- Feature configuration, such as vocabulary size and n-gram settings.

### Outputs
- Numeric TF-IDF feature matrices.
- Fitted vectorizer artifact at `artifacts/features/phase6/tfidf_vectorizer.joblib`.
- Text/feature exploration outputs, depending on the configured run.

### Verification status
The TF-IDF vectorizer artifact was later inspected and found to contain 20,000 features. The phase runner was supplied. Confirm the exact Phase 6 test summary from the local project when preparing a formal audit.

---

## Phase 7 — Traditional machine-learning sentiment modeling

### Objective
Train a traditional ML baseline for customer sentiment classification.

### What was done
A Phase 7 training script was part of the roadmap. Later confirmed artifacts show that the project contains several sentiment classifiers:
- Logistic Regression.
- Naive Bayes.
- Soft-voting ensemble.
- A selected `best_model.joblib`.

The selected model inspected later was a scikit-learn `LogisticRegression` classifier with classes `negative`, `neutral`, and `positive`.

### Architecture

```text
Prepared text
    |
    v
TF-IDF vectorizer
    |
    v
Sparse feature matrix
    |
    v
Train candidate classifiers
    |
    v
Validation / model selection
    |
    v
Selected classifier + vectorizer
```

### Inputs
- Cleaned feedback text and sentiment labels.
- Training and validation splits.
- TF-IDF configuration and classifier hyperparameters.

### Outputs
Known model artifacts include:
- `artifacts/models/phase9/best_model.joblib`
- `artifacts/models/phase9/logistic_regression.joblib`
- `artifacts/models/phase9/naive_bayes.joblib`
- `artifacts/models/phase9/soft_voting_ensemble.joblib`
- `artifacts/features/phase6/tfidf_vectorizer.joblib`

The selected sentiment model has three output classes and expects 20,000 TF-IDF features.

### Verification status
The artifacts were inspected later and the Logistic Regression model's type, classes, and feature count were confirmed. The precise Phase 7 training run and metrics are not confirmed by the retained evidence. The later Phase 9 artifact directory naming should not be interpreted as proof that Phase 7 and Phase 9 are identical phases.

---

## Phase 8 — Deep learning and Transformer modeling

### Objective
Introduce contextual language representations through a Transformer-based sentiment model.

### What was done
A Phase 8 runner was supplied:

```text
scripts/run_phase8.py
```

A DistilBERT model directory was later found:

```text
artifacts/models/phase8/distilbert/
```

It contained model configuration, `model.safetensors`, and tokenizer files.

### Architecture

```text
Feedback text
     |
     v
Tokenizer
     |
     v
Token IDs + attention mask
     |
     v
DistilBERT encoder
     |
     v
Classification head
     |
     v
Sentiment logits / probabilities
     |
     v
Predicted sentiment class
```

Unlike TF-IDF, a Transformer uses contextual token representations. The tokenizer and model must be deployed together, and inference preprocessing must match training preprocessing.

### Inputs
- Text examples and labels.
- Train/validation/test splits.
- DistilBERT tokenizer and model configuration.
- Training parameters.

### Outputs
- Fine-tuned Transformer model files.
- Tokenizer configuration and vocabulary files.
- Evaluation predictions and training logs, depending on the run.

### Verification status
The DistilBERT artifact directory and its key files were found. The exact final model metrics and successful end-to-end Transformer inference were not confirmed in the retained record.

---

## Phase 9 — Aspect-based sentiment analysis

### Objective
Move beyond a single overall sentiment label and support sentiment associated with aspects of a product or service.

### What was done
The broader roadmap included aspect-based sentiment analysis. The current persistence model includes `AspectPrediction` fields for aspect, sentiment label, confidence, and text offsets. The inference API later included an `aspect` task route, but the model-artifact inspection found no dedicated aspect model artifact.

### Architecture

```text
Customer feedback
      |
      v
Aspect identification
      |
      v
Aspect candidates
      |
      v
Sentiment for each aspect
      |
      v
AspectPrediction records
```

For example, a review can praise delivery but criticize product quality. Aspect-based analysis aims to represent those separately rather than assigning only one overall label.

### Inputs
- Feedback text.
- Aspect labels or annotated examples, if using supervised training.
- Aspect extraction/classification configuration.

### Outputs
- Aspect names.
- Aspect-level sentiment labels.
- Confidence scores.
- Optional character offsets locating the aspect in the text.

### Verification status
The database schema and inference API support aspect prediction records and an aspect task. However, no dedicated trained aspect model artifact was found during model inspection. Aspect inference should therefore be considered incomplete until an actual model or validated extraction pipeline is registered and tested.

---

## Phase 10 — Emotion and topic classification

### Objective
Enrich sentiment with emotion categories and topic categories.

### What was done
The implementation path included:
- `scripts/prepare_intelligence_data.py`
- `scripts/train_intelligence.py`
- `src/nlp/intelligence/pipeline.py`
- `src/nlp/intelligence/trainer.py`
- `src/nlp/intelligence/label_schema.py`

The allowed emotion labels were:
`anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise`.

A later artifact inspection confirmed:
- `artifacts/models/phase10/emotion_classifier.joblib`
- `artifacts/models/phase10/topic_classifier.joblib`

Both were scikit-learn Pipelines containing TF-IDF and classifier stages.

The emotion model classes were:
`anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise`.

The topic model classes were:
`customer_support`, `delivery`, `other`, `pricing`, `product_features`, `product_quality`, `refund`, `usability`.

### Architecture

```text
Feedback text
     |
     +--------------------------+
     |                          |
     v                          v
Emotion pipeline           Topic pipeline
     |                          |
 TF-IDF + classifier       TF-IDF + classifier
     |                          |
     v                          v
Emotion label              Topic label
     |                          |
     +------------+-------------+
                  |
                  v
       Structured intelligence output
```

### Inputs
- Feedback text.
- Emotion annotations and topic annotations.
- Allowed label schema.
- Train/validation/test partitions.

### Outputs
- Emotion classifier artifact.
- Topic classifier artifact.
- Predicted emotion/topic labels and confidence values.
- Training and evaluation outputs, depending on the script.

### Known data-quality issue
Training initially failed because `emotion_label` contained `NaN`, which is not one of the allowed seven emotion labels. Missing labels must be reviewed or excluded according to a documented annotation policy. They must not be automatically filled with a guessed emotion.

The Phase 10 processed directory was observed to contain `feedback_annotation_template.csv` (approximately 51 MB), and a completed annotation dataset was not confirmed at that point.

### Model-quality caveat
Later evaluation outputs observed for the emotion and topic models were modest:
- Emotion macro-F1 approximately 0.253 and accuracy approximately 0.575.
- Topic macro-F1 approximately 0.230 and accuracy approximately 0.397.

These values indicate that the models should be treated as experimental/low-confidence until labels, class balance, and model performance are improved. Do not represent them as production-grade intelligence without further validation.

### Verification status
The model artifacts were found and inspected. The earlier annotation issue and modest evaluation results mean that artifact existence does not establish that the models are reliable.

---

## Phase 11 — Model evaluation, benchmarking, and optimization

### Objective
Compare candidate models using standardized predictions and select models using validation data rather than test-set tuning.

### What was designed
The evaluation package included components for:
- Prediction data loading.
- Classification metrics.
- Error analysis.
- Latency benchmarking.
- Bootstrap confidence intervals.
- Model selection.
- Evaluation orchestration.

The configuration and runner were:
- `configs/phase11_evaluation.yaml`
- `scripts/run_phase11.py`
- `scripts/evaluation_pipeline.py`

### Architecture

```text
Candidate model predictions
          |
          v
Standardized prediction CSVs
          |
          v
Evaluation data loader
          |
          +------> Classification metrics
          |
          +------> Confusion matrix / error analysis
          |
          +------> Calibration / ECE
          |
          +------> Bootstrap confidence intervals
          |
          +------> Latency benchmark
          |
          v
Validation-based model selection
          |
          v
Held-out test evaluation
          |
          v
Reports and comparison tables
```

The intended selection criterion was validation macro-F1. The held-out test set is used for final reporting, not repeated model selection.

### Inputs
Standardized prediction CSVs for each task/model, including validation and test predictions. A known expected input path was:

```text
data/evaluation/phase11/sentiment/validation_traditional.csv
```

Other task/model CSVs follow the configured naming and schema.

### Outputs
Planned outputs included:
- `artifacts/reports/phase11/phase11_summary.json`
- Validation comparison CSVs.
- Test metric reports.
- Confusion matrices and error-analysis reports.
- Calibration and latency reports.

### Verification status
The evaluation runner reached CSV loading but failed when the required `validation_traditional.csv` input was missing. Predictions must be exported from real models; they must not be fabricated to satisfy the evaluation pipeline. Therefore the Phase 11 evaluation results were not fully confirmed in the retained history.

---

## Phase 12 — Error analysis, annotation audit, and model-improvement insights

### Objective
Use evaluation and annotation evidence to identify why models fail and which data-quality problems should be addressed.

### What was done
Files included:
- `configs/phase12_analysis.yaml`
- `src/analysis/phase12_pipeline.py`
- `scripts/run_phase12.py`

The pipeline produced four analysis sections:
1. `prediction_errors`
2. `annotation_audit`
3. `class_imbalance`
4. `human_review`

The user confirmed that the Phase 12 run processed 483 Phase 10 rows and created:

```text
artifacts/reports/phase12/phase12_summary.json
```

### Architecture

```text
Phase 10 annotations / predictions
              |
              v
       Phase 12 analysis
              |
      +-------+--------+----------------+
      |                |                |
      v                v                v
Prediction errors  Annotation audit  Class imbalance
      |                |                |
      +----------------+----------------+
                       |
                       v
                Human-review queue
                       |
                       v
              Phase 12 summary report
```

### Inputs
- Phase 10 labeled/annotated data.
- Prediction/error data available from the evaluation workflow.
- Phase 12 YAML configuration.

### Outputs
- Prediction-error analysis.
- Annotation-quality audit.
- Class-imbalance analysis.
- Human-review candidate queue.
- `artifacts/reports/phase12/phase12_summary.json`.

### Important distinction
This phase is an analysis and audit phase. It does not automatically retrain a model or prove that model quality improved. The output identifies work to prioritize in a subsequent annotation/training cycle.

### Verification status
**User-confirmed execution:** 483 Phase 10 rows processed; all four named analysis sections were present; summary file was written to the path above.

---

## Phase 13 — PostgreSQL schema and persistence

### Objective
Create durable relational storage for users, customers, feedback, model metadata, predictions, and topics.

### What was done
The database layer used SQLAlchemy models, repositories, services, and Alembic migrations.

Known files included:
- `src/database/models.py`
- `src/database/repositories.py`
- `src/database/services.py`
- `src/database/session.py`
- Alembic configuration and migration files.
- `scripts/check_database.py`

The database was configured as `customer_feedback_db`.

### Main entities/tables
The confirmed schema included:
- `users`
- `customers`
- `feedback`
- `model_registry`
- `sentiment_predictions`
- `emotion_predictions`
- `aspect_predictions`
- `topics`
- `feedback_topics`

### Architecture

```text
API route / service
        |
        v
Database service (transaction boundary)
        |
        v
Repository layer
        |
        v
SQLAlchemy ORM models
        |
        v
SQLAlchemy session
        |
        v
PostgreSQL
```

Alembic records schema changes as versioned migrations. SQLAlchemy models describe application-side table mappings. A migration is generated and applied to make the database schema match the model definitions.

### Inputs
- Database URL and credentials.
- SQLAlchemy model definitions.
- Alembic migration scripts.
- Feedback, customer, user, model, and prediction data.

### Outputs
- PostgreSQL database and versioned schema.
- Persisted feedback and prediction records.
- Repository methods and transaction-aware service operations.

### Verification status
The project had a PostgreSQL database and migration revision `a098ebcd9971`. The table names and important columns were inspected. The database was used by subsequent API work.

---

## Phase 14 — Feedback management API

### Objective
Expose feedback creation, retrieval, update, and deletion through FastAPI.

### What was done
The feedback API included CRUD routes and database dependency injection. The central API router included the feedback router. Integration tests used isolated SQLite and dependency overrides to avoid relying on the developer's production PostgreSQL database during tests.

Known endpoint pattern:
- `POST /api/v1/feedback`
- `GET /api/v1/feedback`
- `GET /api/v1/feedback/{feedback_id}`
- `PATCH /api/v1/feedback/{feedback_id}`
- `DELETE /api/v1/feedback/{feedback_id}`

The database dependency adapter was:

```python
from collections.abc import Generator
from sqlalchemy.orm import Session
from src.database.session import get_db

def get_database_session() -> Generator[Session, None, None]:
    yield from get_db()
```

### Architecture

```text
HTTP request
    |
    v
Feedback route
    |
    v
Pydantic request validation
    |
    v
Feedback service / repository
    |
    v
SQLAlchemy session
    |
    v
PostgreSQL feedback table
    |
    v
Pydantic response serialization
```

### Inputs
- JSON feedback payload: review text and supported metadata.
- Optional pagination/filter parameters.
- Feedback ID for read/update/delete operations.
- Auth/database dependencies as configured.

### Outputs
- Created feedback record.
- Paginated feedback response.
- Single feedback record.
- Updated record or deletion confirmation.
- Validation and not-found errors where appropriate.

### Verification status
**User-confirmed:** 14 feedback API integration tests passed.

---

## Phase 15 — JWT authentication and role-based access control

### Objective
Protect API operations and distinguish permissions by user role.

### What was done
Implemented:
- Password hashing and verification using `pwdlib` with Argon2.
- JWT access-token creation and decoding.
- Registration, login, and current-user routes.
- Current-user dependency and role-check dependencies.
- Roles including `admin`, `analyst`, and `employee`.

Important modules:
- `src/core/security.py`
- `src/schemas/auth.py`
- `src/services/authentication.py`
- `src/api/dependencies/authentication.py`
- `src/api/routes/auth.py`

Known routes:
- `POST /api/v1/auth/register`
- `POST /api/v1/auth/login`
- `GET /api/v1/auth/me`

### Architecture

```text
Client
  |
  v
Login endpoint
  |
  v
Authentication service
  |
  +----> User repository / PostgreSQL
  |
  v
Password hash verification
  |
  v
JWT access token
  |
  v
Client sends Bearer token
  |
  v
JWT verification dependency
  |
  v
Current user + role dependency
  |
  v
Protected endpoint
```

### Inputs
- Registration: email, password, and supported profile fields.
- Login: email and password.
- `JWT_SECRET_KEY`, algorithm, and expiration settings.
- Bearer token on protected API requests.

### Outputs
- Password hash stored in the user record, not the plaintext password.
- JWT access token.
- Current-user profile.
- Authorized response or HTTP 401/403 error.

### Security notes
- The JWT secret must be kept out of source control.
- Passwords must never be logged.
- Production secrets should be supplied through deployment environment variables.
- The `set JWT_SECRET_KEY=...` command on Windows CMD only affects that terminal session.

### Verification status
The user reported that the authentication tests passed.

---

## Phase 16 — NLP inference API

### Objective
Expose trained NLP models through authenticated API endpoints and optionally persist predictions against feedback records.

### What was done
The inference API accepted text and a task name. Supported task routes included sentiment, emotion, topic, and aspect. The route used the authenticated analyst/admin role dependency and a model-inference service.

Known modules:
- `src/schemas/inference.py`
- `src/api/routes/inference.py`
- `src/services/model_inference.py`

The service was designed to:
- Find the active model in `model_registry`.
- Resolve its artifact path.
- Load joblib or Transformer artifacts.
- Run task-specific prediction.
- Return label, confidence, probabilities, and model metadata.
- Persist predictions when a `feedback_id` is supplied.

### Architecture

```text
POST /inference/{task}
        |
        v
JWT + analyst/admin authorization
        |
        v
Request schema validation
        |
        v
ModelInferenceService
        |
        v
Active ModelRegistry record
        |
        v
Resolve/load model artifact
        |
        v
Task-specific preprocessing + prediction
        |
        +------> Optional database persistence
        |
        v
Structured inference response
```

### Inputs
Example request:

```json
{
  "text": "The product is excellent and delivery was fast.",
  "feedback_id": null
}
```

The actual request schema also supports an optional feedback UUID. The task is part of the URL path.

### Outputs
- Task name.
- Predicted label.
- Confidence.
- Class probabilities, where available.
- Model name and version.
- Optional feedback ID.
- Optional sentiment label for relevant response cases.

### Error handling
- Missing active model: HTTP 503.
- Model execution failure: HTTP 500.
- Invalid request: HTTP 422.
- Invalid or missing authentication: HTTP 401/403.
- Unknown feedback ID: validation/not-found response according to route logic.

### Known registered models
The following models were registered in PostgreSQL:
- Sentiment: `logistic_regression`, artifact `artifacts/models/phase9/best_model.joblib`.
- Emotion: `emotion_classifier`, artifact `artifacts/models/phase10/emotion_classifier.joblib`.
- Topic: `topic_classifier`, artifact `artifacts/models/phase10/topic_classifier.joblib`.

The sentiment registry metadata includes the TF-IDF vectorizer path. The standalone sentiment classifier expects 20,000 features. Emotion and topic artifacts are pipelines with their own TF-IDF stages.

No dedicated aspect model artifact was found during inspection.

### Verification status
The user reported that inference API tests passed after correcting model-service imports and matching the expected missing-model error message. These API tests do not by themselves prove that every real model returns a correct prediction. A separate real-model inference validation script was supplied; its final successful output was not retained here.

---

## Phase 17 — Analytics API

### Objective
Aggregate feedback and prediction records into dashboard-ready metrics.

### What was implemented in code
The phase supplied:
- `src/schemas/analytics.py`
- `src/services/analytics.py`
- `src/api/routes/analytics.py`

The analytics service was designed to calculate:
- Total feedback and average rating.
- Counts of sentiment, emotion, and topic predictions.
- Sentiment distribution.
- Emotion distribution.
- Topic distribution.
- Feedback volume trends over time.

Known endpoints:
- `GET /api/v1/analytics/overview`
- `GET /api/v1/analytics/sentiment`
- `GET /api/v1/analytics/emotions`
- `GET /api/v1/analytics/topics`
- `GET /api/v1/analytics/trends`

The routes were intended to be protected for analyst/admin roles.

### Architecture

```text
Streamlit dashboard request
          |
          v
Analytics API route
          |
          v
Authentication / role check
          |
          v
AnalyticsService
          |
          v
SQLAlchemy aggregate queries
          |
          v
Feedback + prediction + topic tables
          |
          v
Pydantic analytics response
          |
          v
Streamlit chart / metric
```

### Inputs
- Optional `start_date` and `end_date` filters.
- Authenticated analyst/admin token.
- Persisted feedback and prediction rows.

### Outputs
Overview response fields:
- `total_feedback`
- `average_rating`
- `sentiment_predictions`
- `emotion_predictions`
- `topic_predictions`

Distribution responses:
- Total count.
- Label and count.
- Average confidence when available.

Trend responses:
- Total count.
- Date and feedback count items.

### Important implementation consideration
Date filters should use consistent inclusive start/end semantics. Prediction counts may count prediction records rather than unique feedback records if multiple predictions exist for one feedback item. This should be documented in dashboard interpretation.

### Verification status
The Phase 17 code and router registration instructions were supplied. A successful Phase 17 test run was not confirmed in the retained record.

---

## Phase 18 — Streamlit analytics dashboard

### Objective
Provide a user-facing dashboard for authenticated customer-feedback analytics.

### What was implemented in code
The supplied frontend files were:
- `frontend/api_client.py`
- `frontend/components.py`
- `frontend/streamlit_app.py`
- `frontend/requirements.txt`

The API client manages the backend base URL, Bearer token, login, current-user lookup, and analytics requests. The Streamlit app provides a sign-in page, session-state token handling, sidebar date filters, logout, overview metrics, and tabs for sentiment, emotion, topic, and trend analytics.

### Architecture

```text
User browser
    |
    v
Streamlit application :8501
    |
    v
APIClient (HTTP requests)
    |
    | Authorization: Bearer <JWT>
    v
FastAPI :8000/api/v1
    |
    v
Authentication + analytics routes
    |
    v
Analytics service
    |
    v
PostgreSQL
    |
    v
JSON responses
    |
    v
Streamlit metrics / charts / tables
```

### Inputs
- User email and password.
- API base URL, normally `http://127.0.0.1:8000/api/v1` locally.
- Optional date filters.
- Analytics JSON responses from Phase 17.

### Outputs
- Authenticated dashboard session.
- Overview metric cards.
- Sentiment, emotion, and topic distributions.
- Feedback trend chart.
- Tables underlying visualizations.
- Logout/session reset.

### Current limitation
The supplied Phase 18 dashboard is an analytics dashboard. It does not, by itself, implement a complete feedback-upload workflow or an interactive inference form.

### Verification status
The code files were supplied, but the user subsequently reported the message:

`Cannot connect to FastAPI. Make sure the backend is running on http://127.0.0.1:8000/api/v1.`

Therefore, the frontend-to-backend connection has not yet been confirmed. The backend must start successfully, and its API URL must be reachable before Phase 18 can be marked verified.

---

## Phase 19 — Docker packaging, Compose deployment, and CI/CD

### Objective
Package the backend and frontend into containers, run PostgreSQL as a service, and automate tests/builds in GitHub Actions.

### What was supplied
- `deployment/docker/backend.Dockerfile`
- `deployment/docker/frontend.Dockerfile`
- `docker-compose.yml`
- `.env.example`
- `.dockerignore`
- `.github/workflows/ci.yml`

### Architecture

```text
                 Docker Compose network
       +----------------+------------------+
       |                |                  |
       v                v                  v
  PostgreSQL         FastAPI            Streamlit
  container          container          container
       ^                |                  |
       |                +<-----------------+
       |
       +---- persistent named volume

GitHub Actions:
checkout -> install -> pytest -> build backend image -> build frontend image
```

The Streamlit container uses `http://backend:8000/api/v1` to reach FastAPI over the Compose network. A browser on the host uses `http://localhost:8501` to reach Streamlit.

### Inputs
- Project source and dependencies.
- Model artifacts required by inference.
- Dockerfiles and Compose configuration.
- `.env` values for PostgreSQL and JWT secrets.
- GitHub repository and workflow configuration.

### Outputs
- Backend Docker image.
- Frontend Docker image.
- PostgreSQL container and persistent volume.
- Running container network.
- CI test/build results.

### Commands

```cmd
docker compose config
docker compose up --build
docker compose ps
docker compose logs backend
docker compose logs frontend
docker compose logs db
```

### Issues encountered
1. Compose initially reported that `POSTGRES_PASSWORD` was not set. The `.env` file needs actual values for required variables.
2. Compose then failed to connect to `npipe:////./pipe/dockerDesktopLinuxEngine`. This indicates Docker Desktop's Linux engine was not running or reachable.

### Verification status
Docker Compose configuration was corrected at the environment-variable level, but the Docker engine connection failed. Container builds, database startup, migrations inside the container, and CI success are therefore **not confirmed**.

---

## Phase 20 — End-to-end checks, monitoring, and production readiness

### Objective
Add operational health checks and a repeatable way to verify that the deployed services work together.

### What was supplied
- `src/monitoring/__init__.py`
- `src/monitoring/observability.py`
- `src/api/routes/readiness.py`
- `scripts/production_smoke_test.py`
- `tests/system/test_readiness.py`

The middleware was designed to add request IDs, response-time headers, and basic security headers. The readiness router provides liveness and database readiness endpoints. The smoke-test script checks API, database readiness, and frontend availability, with optional authenticated analytics and sentiment-inference checks.

### Architecture

```text
Incoming HTTP request
        |
        v
Observability middleware
        |
        +----> Request ID
        +----> Response timing
        +----> Request log
        |
        v
FastAPI router
        |
        +----> /system/live
        |
        +----> /system/ready
        |          |
        |          v
        |      Database SELECT 1
        |
        +----> Auth / Feedback / Inference / Analytics
```

### Inputs
- HTTP requests.
- Database session and connectivity.
- Running FastAPI and Streamlit services.
- Optional smoke-test analyst/admin credentials.
- Environment variables for service URLs.

### Outputs
- Liveness JSON response.
- Database readiness JSON response.
- Request ID and response-time headers.
- Application request logs.
- Smoke-test pass/fail report.
- System-test results.

### Expected endpoints
Assuming the API router is mounted under `/api/v1`:
- `GET /api/v1/system/live`
- `GET /api/v1/system/ready`

### Verification status
The Phase 20 code was supplied, but the import checks, complete test suite, live system tests, and smoke tests have not yet been confirmed by the user. The Docker issue from Phase 19 also remains unresolved.

---

# 3. End-to-end data contracts

This section summarizes the main information passed between phases.

| Stage | Input | Processing | Output |
|---|---|---|---|
| Ingestion | Raw CSV/review export | Load and map columns | Standardized records |
| Validation | Standardized records | Required-field and quality checks | Valid/rejected records and report |
| Preprocessing | Valid feedback text | Normalize and clean | Prepared text |
| Feature engineering | Prepared text | Fit/transform TF-IDF | Sparse feature matrix and vectorizer |
| Sentiment modeling | Features + sentiment labels | Train classifier | Sentiment model |
| Transformer modeling | Tokenized text + labels | Fine-tune Transformer | Model and tokenizer |
| Emotion modeling | Text + emotion labels | Train classifier | Emotion model |
| Topic modeling | Text + topic labels | Train classifier | Topic model |
| Evaluation | Actual predictions + labels | Metrics and error analysis | Comparison and reports |
| Audit | Labels, predictions, evaluation outputs | Quality and imbalance analysis | Review queue and audit report |
| Persistence | Feedback/model/prediction objects | ORM and transactions | PostgreSQL rows |
| API | HTTP request + token | Validate, authorize, process | JSON response |
| Dashboard | API JSON | Aggregate display and charting | Metrics, charts, tables |
| Deployment | Code, dependencies, configuration | Build and run containers | Services |
| Monitoring | HTTP and DB checks | Health, logs, timing | Operational status |

## 3.1 Example raw feedback input

The exact dataset schema depends on the source. A representative input might be:

```json
{
  "review_id": "review-001",
  "review_text": "The product is excellent, but delivery was late.",
  "rating": 3,
  "source": "amazon",
  "language": "en"
}
```

The ingestion phase maps source-specific column names into the platform's canonical schema. The original raw source should remain preserved so that preprocessing is reproducible.

## 3.2 Example inference request

```http
POST /api/v1/inference/sentiment
Authorization: Bearer <access-token>
Content-Type: application/json
```

```json
{
  "text": "The product is excellent and delivery was fast."
}
```

## 3.3 Representative inference response

The exact values are generated by the active model and must not be hardcoded:

```json
{
  "task": "sentiment",
  "label": "<model-predicted-label>",
  "confidence": 0.0,
  "probabilities": {
    "negative": 0.0,
    "neutral": 0.0,
    "positive": 0.0
  },
  "model_name": "<registered-model-name>",
  "model_version": "<registered-model-version>",
  "feedback_id": null
}
```

## 3.4 Example analytics overview

```json
{
  "total_feedback": 0,
  "average_rating": null,
  "sentiment_predictions": 0,
  "emotion_predictions": 0,
  "topic_predictions": 0
}
```

These are schema examples, not claims about the current database's actual counts.

---

# 4. Database architecture

The database stores operational application data and model outputs. The trained model files remain in the artifact directory and are referenced by model registry records.

## 4.1 Main entities

| Table | Purpose |
|---|---|
| `users` | User identity, password hash, and role |
| `customers` | Customer identity or source-system mapping |
| `feedback` | Original and normalized customer feedback |
| `model_registry` | Model name, version, task, framework, artifact path, metrics, active status |
| `sentiment_predictions` | Sentiment label, confidence, probabilities, model and feedback links |
| `emotion_predictions` | Emotion label, confidence, probabilities, model and feedback links |
| `aspect_predictions` | Aspect, aspect sentiment, confidence, offsets, model and feedback links |
| `topics` | Topic taxonomy |
| `feedback_topics` | Feedback-to-topic association and confidence |

## 4.2 Why separate feedback and predictions?

A feedback record represents the original customer statement. A prediction represents the output of a particular model version at a particular time. Keeping them separate makes it possible to:
- Re-run a new model without overwriting the original review.
- Compare model versions.
- Track confidence and probabilities.
- Preserve multiple prediction tasks for one feedback record.
- Audit the model that produced a prediction.

## 4.3 Model registry role

The `model_registry` table stores metadata such as:
- `model_name`
- `model_version`
- `task`
- `framework`
- `artifact_path`
- `metrics`
- `is_active`

The model artifact itself is loaded from its artifact path. The active model lookup determines which registered model is used for a task.

---

# 5. Security architecture

1. Passwords are hashed with Argon2 via `pwdlib`.
2. Login issues a signed JWT access token.
3. The client sends the token in the `Authorization: Bearer` header.
4. FastAPI dependencies decode and validate the token.
5. Role dependencies restrict protected routes.
6. Secrets are loaded from environment variables.
7. `.env` must not be committed to source control.

Roles used in the implementation include:
- `admin`
- `analyst`
- `employee`

The current inference and analytics routes were designed for analyst/admin access. The precise permissions should always be checked against the role dependencies in the current source code.

---

# 6. Running the project locally

Activate the established environment:

```cmd
conda activate ai
cd /d "C:\Users\prasa\Desktop\project-1\project-2\NLP_Customer_Feedback_Intelligence"
```

## 6.1 Start FastAPI

```cmd
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 6.2 Start Streamlit in another terminal

```cmd
conda activate ai
cd /d "C:\Users\prasa\Desktop\project-1\project-2\NLP_Customer_Feedback_Intelligence"
set FRONTEND_API_URL=http://127.0.0.1:8000/api/v1
streamlit run frontend/streamlit_app.py
```

Dashboard:

```text
http://localhost:8501
```

## 6.3 Run tests

```cmd
pytest -v
```

Run the live system tests only after starting the API, database, and frontend:

```cmd
set RUN_SYSTEM_TESTS=1
pytest -v tests/system/
```

Run the smoke test:

```cmd
python scripts/production_smoke_test.py
```

---

# 7. Verification ledger — what is and is not confirmed

This ledger deliberately distinguishes implementation supplied, user-confirmed test results, and unresolved work. A phase should not be called complete solely because code was generated.

| Phase | Subject | Evidence/status |
|---|---|---|
| 1 | Requirements and architecture | Planning artifacts supplied; design phase |
| 2 | Application foundation | User confirmed Phase 2 completed |
| 3 | Dataset loading/profiling | Code supplied; import-path issues were addressed; full run not confirmed here |
| 4 | Ingestion/validation | Runner supplied; final successful run not confirmed here |
| 5 | Preprocessing | Runner supplied; final outputs not fully confirmed here |
| 6 | Feature engineering | TF-IDF vectorizer artifact later inspected; exact full test summary not retained |
| 7 | Traditional ML | Sentiment artifacts later inspected; exact training-run evidence incomplete |
| 8 | Transformers | DistilBERT files found; final model metrics/inference not confirmed |
| 9 | Aspect analysis | Persistence/API support exists; no dedicated trained aspect model found |
| 10 | Emotion/topic | Artifacts found; annotation issue and modest evaluation metrics require caution |
| 11 | Evaluation | Runner reached input loading but expected prediction CSV was missing |
| 12 | Error/data audit | User confirmed 483 rows, four analysis sections, summary file |
| 13 | PostgreSQL persistence | Migration and tables inspected; database used in subsequent phases |
| 14 | Feedback API | User reported 14 integration tests passed |
| 15 | JWT/RBAC | User reported authentication tests passed |
| 16 | Inference API | User reported API tests passed; real-model validation should be separately confirmed |
| 17 | Analytics API | Code supplied; test result not confirmed |
| 18 | Streamlit analytics dashboard | Code supplied; frontend reported FastAPI connection failure |
| 19 | Docker/CI | Compose env issue addressed; Docker Linux engine unavailable; build/deployment unverified |
| 20 | Monitoring/system tests | Code supplied; import, full tests, and live smoke tests unconfirmed |

## 7.1 Known model limitations

- Sentiment Logistic Regression artifact: three classes and 20,000 TF-IDF input features.
- Emotion model: seven classes; observed macro-F1 around 0.253 and accuracy around 0.575.
- Topic model: eight classes; observed macro-F1 around 0.230 and accuracy around 0.397.
- Aspect model: no dedicated artifact found in the inspection.
- Transformer model: DistilBERT artifact files exist, but a successful final inference/benchmark was not confirmed.

These observations are important for honest portfolio presentation. Do not claim all NLP tasks have production-grade accuracy.

## 7.2 Known deployment limitation

The last Docker error was:

```text
failed to connect to the docker API at
npipe:////./pipe/dockerDesktopLinuxEngine
The system cannot find the file specified.
```

This indicates Docker Desktop's Linux engine was not available to the Docker CLI at that time. It is not proof of a Dockerfile bug. Container builds and Compose deployment remain unverified until the engine starts and the services pass their checks.

---

# 8. Recommended final architecture diagram

```text
                         CUSTOMER / ANALYST
                                |
                    +-----------+-----------+
                    |                       |
                    v                       v
               Streamlit UI             API clients
                :8501                       |
                    |                       |
                    +-----------+-----------+
                                |
                                v
                         FastAPI :8000
                                |
       +------------------------+-------------------------+
       |            |           |          |              |
       v            v           v          v              v
     Auth        Feedback    Inference   Analytics      System
       |            |           |          |           monitoring
       |            |           |          |
       |            |           v          |
       |            |      Model service   |
       |            |           |          |
       |            |           v          |
       |            |     Model registry   |
       |            |           |          |
       |            |           v          |
       |            |    Model artifacts   |
       |            |  TF-IDF / sklearn /  |
       |            |     DistilBERT       |
       |            |           |          |
       +------------+-----------+----------+
                                |
                                v
                       SQLAlchemy layer
                                |
                                v
                           PostgreSQL
                                |
                                v
                      Analytics JSON results
                                |
                                v
                         Streamlit charts

Offline ML development:
Raw data -> validation -> preprocessing -> features -> training
          -> evaluation -> error/data audit -> registered artifacts

Deployment:
Docker Compose: PostgreSQL + FastAPI + Streamlit
GitHub Actions: install -> tests -> Docker image builds
```

---

# 9. Final project acceptance criteria

The platform should only be described as fully verified after all of these are true:

- [ ] All expected source modules import successfully.
- [ ] The full existing pytest suite passes.
- [ ] Ingestion and preprocessing can be rerun from documented source data.
- [ ] Training/evaluation reports are reproducible from real labeled data.
- [ ] Model quality is documented honestly for each task.
- [ ] Sentiment, emotion, and topic inference work against registered artifacts.
- [ ] Aspect inference has a real implemented model or a clearly documented supported method.
- [ ] PostgreSQL migrations apply successfully to a clean database.
- [ ] Feedback CRUD endpoints work.
- [ ] JWT login and role authorization work.
- [ ] Analytics endpoints return expected response schemas.
- [ ] Streamlit connects to FastAPI and renders analytics.
- [ ] Docker Desktop engine starts and all containers become healthy.
- [ ] Docker Compose migrations and service startup work.
- [ ] GitHub Actions test and build jobs succeed.
- [ ] Liveness, readiness, and smoke tests pass.

---

# 10. How to describe this project in a portfolio

**NLP-Based Customer Feedback & Sentiment Intelligence Platform**

Designed and developed an enterprise-style customer feedback intelligence platform using Python, FastAPI, Streamlit, PostgreSQL, SQLAlchemy, traditional machine learning, and Transformer-based NLP. Built data ingestion and preprocessing workflows, sentiment/emotion/topic model pipelines, evaluation and annotation-audit utilities, a relational persistence layer, JWT-based authentication and role-based API access, inference and analytics endpoints, and a Streamlit dashboard. Added Docker and CI/CD deployment configuration, along with health checks and production smoke-test tooling.

Only claim Docker deployment, CI success, complete model quality, or production readiness after those items have been verified in the actual environment.
