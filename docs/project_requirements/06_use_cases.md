
# Use Cases

## UC-001: Upload Feedback Dataset

Actor: Data Analyst

Precondition:
User must be authenticated and authorized.

Workflow:
1. User opens the dashboard.
2. User selects a CSV or Excel file.
3. System validates the file.
4. System validates required columns.
5. System identifies invalid records.
6. System stores accepted feedback.
7. System returns ingestion results.

Postcondition:
Accepted records are available for processing.

## UC-002: Analyze Customer Sentiment

Actor: Analyst

Workflow:
1. User selects feedback records.
2. Backend retrieves feedback.
3. Preprocessing pipeline processes text.
4. Sentiment model performs inference.
5. System stores predictions.
6. Backend returns predictions.

Postcondition:
Sentiment predictions are available.

## UC-003: View Sentiment Analytics

Actor: Analyst

Workflow:
1. User opens analytics dashboard.
2. Frontend requests analytics from FastAPI.
3. Backend queries PostgreSQL.
4. Backend calculates aggregated metrics.
5. Frontend displays visualizations.

Postcondition:
User can inspect customer sentiment.

## UC-004: Compare Models

Actor: Data Scientist

Workflow:
1. Scientist selects evaluation experiments.
2. System retrieves model metrics.
3. System compares precision, recall and F1.
4. System displays evaluation results.

Postcondition:
Model comparison report is available.

## UC-005: Authenticate User

Actor: Registered User

Workflow:
1. User submits credentials.
2. Backend validates credentials.
3. Backend generates an access token.
4. User accesses authorized endpoints.

Postcondition:
Authorized access is granted.
