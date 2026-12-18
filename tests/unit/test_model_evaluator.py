
import numpy as np

from sklearn.linear_model import LogisticRegression
from src.models.model_evaluator import ModelEvaluator


def test_model_evaluation_returns_metrics():
    X = np.array([
        [1, 0],
        [0, 1],
        [1, 1],
        [0, 0],
        [2, 0],
        [0, 2],
    ])

    y = ["positive", "negative", "positive",
         "negative", "positive", "negative"]

    model = LogisticRegression()
    model.fit(X, y)

    result = ModelEvaluator.evaluate_model(model, X, y)

    assert "accuracy" in result
    assert "precision_macro" in result
    assert "recall_macro" in result
    assert "f1_macro" in result
    assert 0 <= result["accuracy"] <= 1
    assert 0 <= result["f1_macro"] <= 1
