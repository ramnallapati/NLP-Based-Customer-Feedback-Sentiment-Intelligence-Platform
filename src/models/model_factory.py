
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


class ModelFactory:
    """Create traditional ML classifiers from configuration."""

    @staticmethod
    def create_models(config: dict[str, Any]) -> dict[str, Any]:
        model_config = config["phase7"]["models"]
        random_state = config["phase7"]["random_state"]

        models = {}

        if model_config["logistic_regression"]["enabled"]:
            params = model_config["logistic_regression"]
            models["logistic_regression"] = LogisticRegression(
                C=params["C"],
                max_iter=params["max_iter"],
                class_weight=params["class_weight"],
                random_state=random_state,
                solver="lbfgs",
            )

        if model_config["naive_bayes"]["enabled"]:
            params = model_config["naive_bayes"]
            models["naive_bayes"] = MultinomialNB(
                alpha=params["alpha"]
            )

        if model_config["linear_svm"]["enabled"]:
            params = model_config["linear_svm"]
            models["linear_svm"] = LinearSVC(
                C=params["C"],
                class_weight=params["class_weight"],
                random_state=random_state,
                max_iter=5000,
            )

        if model_config["random_forest"]["enabled"]:
            params = model_config["random_forest"]
            models["random_forest"] = RandomForestClassifier(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                min_samples_split=params["min_samples_split"],
                class_weight=params["class_weight"],
                n_jobs=params["n_jobs"],
                random_state=random_state,
            )

        if not models:
            raise ValueError("No ML models are enabled in ml_config.yaml")

        return models
