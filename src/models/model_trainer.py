
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate


class ModelTrainer:
    """Train and cross-validate multiple ML classifiers."""

    def __init__(
        self,
        models: dict[str, Any],
        random_state: int = 42,
        cv_folds: int = 5,
        scoring: str = "f1_macro",
    ):
        self.models = models
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.scoring = scoring

    def cross_validate_models(self, X, y) -> dict:
        class_counts = y.value_counts()

        minimum_class_count = int(class_counts.min())
        if minimum_class_count < 2:
            raise ValueError(
                "At least two training samples per class are required "
                "for stratified cross-validation."
            )

        folds = min(self.cv_folds, minimum_class_count)

        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=self.random_state,
        )

        results = {}

        for name, model in self.models.items():
            scores = cross_validate(
                model,
                X,
                y,
                cv=cv,
                scoring={
                    "accuracy": "accuracy",
                    "precision_macro": "precision_macro",
                    "recall_macro": "recall_macro",
                    "f1_macro": "f1_macro",
                },
                n_jobs=-1,
                error_score="raise",
            )

            results[name] = {
                metric: float(scores[f"test_{metric}"].mean())
                for metric in [
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                ]
            }

            results[name]["f1_macro_std"] = float(
                scores["test_f1_macro"].std()
            )

        return results

    def train_models(self, X, y) -> dict:
        trained_models = {}

        for name, model in self.models.items():
            fitted_model = clone(model)
            fitted_model.fit(X, y)
            trained_models[name] = fitted_model

        return trained_models

    @staticmethod
    def save_models(
        models: dict,
        output_dir: str | Path,
    ) -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for name, model in models.items():
            joblib.dump(
                model,
                output_path / f"{name}.joblib",
            )
