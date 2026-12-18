
# Database Design

Database: PostgreSQL

ORM: SQLAlchemy 2.x

## 1. users

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| username | VARCHAR(100) | Username |
| email | VARCHAR(255) | Unique email |
| password_hash | TEXT | Hashed password |
| role | VARCHAR(30) | User role |
| is_active | BOOLEAN | Account status |
| created_at | TIMESTAMP | Creation time |

## 2. customers

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| external_id | VARCHAR(100) | External customer ID |
| created_at | TIMESTAMP | Creation time |

## 3. feedback

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| customer_id | UUID | Customer reference |
| product_id | VARCHAR(100) | Product reference |
| feedback_text | TEXT | Original feedback |
| rating | FLOAT | Customer rating |
| source | VARCHAR(100) | Feedback source |
| language | VARCHAR(20) | Language |
| created_at | TIMESTAMP | Feedback date |

## 4. sentiment_predictions

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| feedback_id | UUID | Feedback reference |
| sentiment_label | VARCHAR(30) | Predicted sentiment |
| confidence_score | FLOAT | Model confidence |
| model_version | VARCHAR(100) | Model version |
| created_at | TIMESTAMP | Prediction date |

## 5. emotion_predictions

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| feedback_id | UUID | Feedback reference |
| emotion_label | VARCHAR(50) | Predicted emotion |
| confidence_score | FLOAT | Model confidence |
| model_version | VARCHAR(100) | Model version |

## 6. aspect_predictions

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| feedback_id | UUID | Feedback reference |
| aspect | VARCHAR(100) | Product aspect |
| sentiment | VARCHAR(30) | Aspect sentiment |
| confidence_score | FLOAT | Confidence |

## 7. topics

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| topic_name | VARCHAR(150) | Topic |
| description | TEXT | Topic description |

## 8. feedback_topics

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| feedback_id | UUID | Feedback reference |
| topic_id | UUID | Topic reference |

## 9. model_registry

| Column | Type | Description |
|---|---|---|
| id | UUID | Primary key |
| model_name | VARCHAR(150) | Model name |
| model_version | VARCHAR(100) | Version |
| model_type | VARCHAR(100) | Model family |
| artifact_path | TEXT | Model artifact |
| metrics | JSONB | Evaluation metrics |
| created_at | TIMESTAMP | Registration date |

## Relationships

- One customer can submit multiple feedback records.
- One feedback record can have multiple predictions.
- One feedback record can have multiple aspects.
- One feedback record can have multiple topics.
- One model can have multiple versions.

## Database Engineering Notes

- Use UUID primary keys.
- Use foreign key constraints.
- Add indexes on frequently filtered columns.
- Use UTC timestamps.
- Use database migrations.
- Use transactions for related writes.
- Do not store raw passwords.
- Add tenant isolation if multi-tenancy is introduced.
