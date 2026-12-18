
"""Inspect trained model artifacts and database prediction schemas."""

import json
import sys
from pathlib import Path

# Add project root to Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib

from src.database.models import (
    ModelRegistry,
    SentimentPrediction,
    EmotionPrediction,
    AspectPrediction,
    FeedbackTopic,
)

MODEL_FILES = [
    "artifacts/models/phase9/best_model.joblib",
    "artifacts/models/phase9/logistic_regression.joblib",
    "artifacts/models/phase9/naive_bayes.joblib",
    "artifacts/models/phase9/soft_voting_ensemble.joblib",
    "artifacts/models/phase10/emotion_classifier.joblib",
    "artifacts/models/phase10/topic_classifier.joblib",
    "artifacts/features/phase6/tfidf_vectorizer.joblib",
]

print("\n========== MODEL ARTIFACT INSPECTION ==========")

for relative_path in MODEL_FILES:
    path = PROJECT_ROOT / relative_path

    print(f"\nFILE: {relative_path}")

    if not path.exists():
        print("STATUS: MISSING")
        continue

    try:
        artifact = joblib.load(path)

        print("TYPE:", type(artifact).__name__)
        print("CLASS:", type(artifact).__module__)

        if isinstance(artifact, dict):
            print("BUNDLE KEYS:", list(artifact.keys()))

        if hasattr(artifact, "named_steps"):
            print("PIPELINE STEPS:", list(artifact.named_steps.keys()))

        if hasattr(artifact, "classes_"):
            print("CLASSES:", artifact.classes_)

        if hasattr(artifact, "n_features_in_"):
            print("INPUT FEATURES:", artifact.n_features_in_)

        print(
            "PREDICT:",
            hasattr(artifact, "predict"),
            "| PREDICT_PROBA:",
            hasattr(artifact, "predict_proba"),
        )

        if hasattr(artifact, "get_feature_names_out"):
            print(
                "FEATURE NAMES:",
                len(artifact.get_feature_names_out()),
            )

    except Exception as exc:
        print("INSPECTION ERROR:", repr(exc))


print("\n========== DATABASE MODEL SCHEMAS ==========")

for model in [
    ModelRegistry,
    SentimentPrediction,
    EmotionPrediction,
    AspectPrediction,
    FeedbackTopic,
]:
    print(f"\nTABLE: {model.__tablename__}")
    print("COLUMNS:", list(model.__table__.columns.keys()))


print("\n========== MODEL REPORTS ==========")

for relative_path in [
    "artifacts/reports/phase9/best_model.json",
    "artifacts/reports/phase8/label_mapping.json",
    "artifacts/reports/phase10/emotion_metrics.json",
    "artifacts/reports/phase10/topic_metrics.json",
]:
    path = PROJECT_ROOT / relative_path

    print(f"\nFILE: {relative_path}")

    if path.exists():
        try:
            print(json.dumps(json.loads(path.read_text()), indent=2))
        except Exception as exc:
            print("REPORT ERROR:", repr(exc))
    else:
        print("REPORT NOT FOUND")

print("\n========== INSPECTION COMPLETED ==========")
