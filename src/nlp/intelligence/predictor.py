
"""Load trained intelligence models and generate predictions."""

from pathlib import Path
from typing import Any

import joblib


class IntelligencePredictor:
    """Predict customer emotion and feedback topic."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.models: dict[str, Any] = {}

    def load_models(self) -> None:
        """Load available Phase 10 models."""
        for task_name in ("emotion", "topic"):
            model_path = self.model_dir / f"{task_name}_classifier.joblib"

            if model_path.exists():
                self.models[task_name] = joblib.load(model_path)

        if not self.models:
            raise FileNotFoundError(
                f"No Phase 10 models found in {self.model_dir}"
            )

    def _predict_task(
        self,
        task_name: str,
        text: str,
    ) -> dict[str, Any]:
        if task_name not in self.models:
            raise RuntimeError(
                f"The {task_name} model is not loaded. Train it first."
            )

        model = self.models[task_name]
        label = str(model.predict([text])[0])

        probabilities = model.predict_proba([text])[0]
        classes = model.classes_

        scores = {
            str(class_name): float(probability)
            for class_name, probability in zip(classes, probabilities)
        }

        return {
            "label": label,
            "confidence": scores[label],
            "probabilities": scores,
        }

    def predict(self, text: str) -> dict[str, Any]:
        """Return all available predictions for one feedback text."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Feedback text must be a non-empty string.")

        result: dict[str, Any] = {
            "text": text.strip(),
            "predictions": {},
        }

        for task_name in self.models:
            result["predictions"][task_name] = self._predict_task(
                task_name,
                text.strip(),
            )

        return result

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict a batch of feedback records."""
        return [self.predict(text) for text in texts]
