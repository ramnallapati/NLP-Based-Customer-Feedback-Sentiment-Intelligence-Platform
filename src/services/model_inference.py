
"""Load registered ML artifacts and perform real NLP inference."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sqlalchemy import select
from sqlalchemy.orm import Session
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.database.models import ModelRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_VECTORIZER_PATH = (
    "artifacts/features/phase6/tfidf_vectorizer.joblib"
)


class ModelInferenceError(Exception):
    """Raised when a registered model fails during inference."""


class ModelUnavailableError(Exception):
    """Raised when a requested task has no usable active model."""


def resolve_artifact_path(path_value: str) -> Path:
    """Resolve a model path relative to the project root."""

    path = Path(path_value)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()

    if not path.exists():
        raise ModelUnavailableError(
            f"Model artifact does not exist: {path}"
        )

    return path


@lru_cache(maxsize=16)
def load_joblib_artifact(path: str) -> Any:
    """Load and cache a joblib artifact."""

    import joblib

    return joblib.load(path)


@lru_cache(maxsize=8)
def load_transformer_artifacts(path: str):
    """Load and cache a Hugging Face sequence classifier."""

    model_path = str(resolve_artifact_path(path))

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


def get_active_model(db: Session, task: str) -> ModelRegistry:
    """Return the newest active registered model for a task."""

    statement = (
        select(ModelRegistry)
        .where(
            ModelRegistry.task == task,
            ModelRegistry.is_active.is_(True),
        )
        .order_by(ModelRegistry.created_at.desc())
        .limit(1)
    )

    model_record = db.execute(statement).scalar_one_or_none()

    if model_record is None:
        raise ModelUnavailableError(
            f"No active registered model for task '{task}'."
        )

    if not model_record.artifact_path:
        raise ModelUnavailableError(
            f"No active registered model for task '{task}'."
        )

    return model_record


def _probability_result(
    labels: list[str],
    probabilities: np.ndarray,
) -> tuple[str, float, dict[str, float]]:
    """Convert model probabilities into a prediction result."""

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    ).reshape(-1)

    if len(labels) != len(probabilities):
        raise ModelInferenceError(
            "Model class labels do not match probability dimensions."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ModelInferenceError(
            "Model returned invalid probability values."
        )

    best_index = int(np.argmax(probabilities))

    probability_map = {
        str(label): float(probability)
        for label, probability in zip(labels, probabilities)
    }

    return (
        str(labels[best_index]),
        float(probabilities[best_index]),
        probability_map,
    )


def _predict_sklearn(
    model_record: ModelRegistry,
    text: str,
) -> tuple[str, float, dict[str, float]]:
    """Predict using a scikit-learn model or pipeline."""

    model_path = resolve_artifact_path(
        model_record.artifact_path
    )

    model = load_joblib_artifact(str(model_path))

    # Phase 10 emotion and topic models are complete pipelines.
    if hasattr(model, "named_steps"):
        probabilities = model.predict_proba([text])[0]
        labels = [str(label) for label in model.classes_]

        return _probability_result(labels, probabilities)

    # Phase 9 sentiment models are standalone classifiers.
    metrics = model_record.metrics or {}

    vectorizer_path_value = metrics.get(
        "vectorizer_path",
        DEFAULT_VECTORIZER_PATH,
    )

    vectorizer_path = resolve_artifact_path(
        vectorizer_path_value
    )

    vectorizer = load_joblib_artifact(str(vectorizer_path))

    features = vectorizer.transform([text])

    probabilities = model.predict_proba(features)[0]
    labels = [str(label) for label in model.classes_]

    return _probability_result(labels, probabilities)


def _predict_transformer(
    model_record: ModelRegistry,
    text: str,
) -> tuple[str, float, dict[str, float]]:
    """Predict using a saved Hugging Face transformer."""

    tokenizer, model, device = load_transformer_artifacts(
        model_record.artifact_path
    )

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512,
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    with torch.inference_mode():
        outputs = model(**encoded)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1,
        )[0].cpu().numpy()

    id2label = model.config.id2label or {}

    labels = [
        str(id2label.get(index, id2label.get(str(index), index)))
        for index in range(len(probabilities))
    ]

    return _probability_result(labels, probabilities)


def predict(
    model_record: ModelRegistry,
    text: str,
) -> dict[str, Any]:
    """Run inference using a registered model."""

    framework = (
        model_record.framework or ""
    ).strip().lower()

    if framework in {"sklearn", "scikit-learn"}:
        label, confidence, probabilities = _predict_sklearn(
            model_record,
            text,
        )

    elif framework in {"transformers", "huggingface"}:
        label, confidence, probabilities = _predict_transformer(
            model_record,
            text,
        )

    else:
        raise ModelUnavailableError(
            f"Unsupported model framework: {framework}"
        )

    return {
        "task": model_record.task,
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities,
        "model_name": model_record.model_name,
        "model_version": model_record.model_version,
        "model_id": model_record.id,
    }


class ModelInferenceService:
    """Service interface used by the FastAPI inference routes."""

    def __init__(self, db: Session):
        self.db = db

    def predict(
        self,
        task: str,
        text: str,
    ) -> dict[str, Any]:
        """Find the active model and generate a prediction."""

        if not text or not text.strip():
            raise ModelInferenceError(
                "Inference text cannot be empty."
            )

        model_record = get_active_model(
            self.db,
            task,
        )

        try:
            return predict(
                model_record=model_record,
                text=text.strip(),
            )

        except ModelUnavailableError:
            raise

        except Exception as exc:
            raise ModelInferenceError(
                f"Inference failed for task '{task}': {exc}"
            ) from exc
