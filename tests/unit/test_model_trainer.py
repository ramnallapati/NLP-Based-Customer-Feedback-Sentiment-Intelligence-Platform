
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from src.models.model_trainer import ModelTrainer


def test_model_trainer_trains_model():
    X = np.array([
        [1, 0],
        [0, 1],
        [2, 0],
        [0, 2],
        [3, 0],
        [0, 3],
        [4, 0],
        [0, 4],
        [5, 0],
        [0, 5],
    ])

    y = pd.Series([
        "positive", "negative",
        "positive", "negative",
        "positive", "negative",
        "positive", "negative",
        "positive", "negative",
    ])

    trainer = ModelTrainer(
        models={"logistic_regression": LogisticRegression()},
        cv_folds=2,
    )

    trained = trainer.train_models(X, y)

    assert "logistic_regression" in trained
    assert hasattr(trained["logistic_regression"], "predict")


def test_cross_validation_returns_metrics():
    X = np.array([
        [1, 0], [0, 1],
        [2, 0], [0, 2],
        [3, 0], [0, 3],
        [4, 0], [0, 4],
    ])

    y = pd.Series([
        "positive", "negative",
        "positive", "negative",
        "positive", "negative",
        "positive", "negative",
    ])

    trainer = ModelTrainer(
        models={"logistic_regression": LogisticRegression()},
        cv_folds=2,
    )

    results = trainer.cross_validate_models(X, y)

    assert "logistic_regression" in results
    assert "f1_macro" in results["logistic_regression"]
