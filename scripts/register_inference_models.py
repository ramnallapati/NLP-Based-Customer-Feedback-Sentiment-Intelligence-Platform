
"""Register the trained NLP models in the model registry."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select

from src.database.models import ModelRegistry
from src.database.session import SessionLocal


MODELS = [
    {
        "model_name": "logistic_regression",
        "model_version": "phase9-v1",
        "task": "sentiment",
        "framework": "sklearn",
        "artifact_path": "artifacts/models/phase9/best_model.joblib",
        "metrics": {
            "vectorizer_path": (
                "artifacts/features/phase6/tfidf_vectorizer.joblib"
            ),
            "selection_metric": "validation_f1_macro",
            "validation_f1_macro": 0.6583520484327812,
        },
    },
    {
        "model_name": "emotion_classifier",
        "model_version": "phase10-v1",
        "task": "emotion",
        "framework": "sklearn",
        "artifact_path": (
            "artifacts/models/phase10/emotion_classifier.joblib"
        ),
        "metrics": {
            "test_accuracy": 0.5753424657534246,
            "test_macro_f1": 0.2525488456252066,
        },
    },
    {
        "model_name": "topic_classifier",
        "model_version": "phase10-v1",
        "task": "topic",
        "framework": "sklearn",
        "artifact_path": (
            "artifacts/models/phase10/topic_classifier.joblib"
        ),
        "metrics": {
            "test_accuracy": 0.3972602739726027,
            "test_macro_f1": 0.22967275826379746,
        },
    },
]


def main():
    db = SessionLocal()

    try:
        for item in MODELS:
            artifact = PROJECT_ROOT / item["artifact_path"]

            if not artifact.exists():
                raise FileNotFoundError(
                    f"Missing model artifact: {artifact}"
                )

            existing = db.execute(
                select(ModelRegistry).where(
                    ModelRegistry.task == item["task"],
                    ModelRegistry.model_name == item["model_name"],
                    ModelRegistry.model_version == item["model_version"],
                )
            ).scalar_one_or_none()

            if existing:
                existing.framework = item["framework"]
                existing.artifact_path = item["artifact_path"]
                existing.metrics = item["metrics"]
                existing.is_active = True
                print(f"UPDATED: {item['task']}")
            else:
                db.add(
                    ModelRegistry(
                        **item,
                        is_active=True,
                    )
                )
                print(f"REGISTERED: {item['task']}")

        db.commit()
        print("\nModel registration completed.")

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
