
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

class ModelComparator:
    """Compare model performance on validation or test data."""

    @staticmethod
    def evaluate(model, X, y_true):
        predictions = model.predict(X)

        return {
            "accuracy": float(
                accuracy_score(y_true, predictions)
            ),
            "precision_macro": float(
                precision_score(
                    y_true,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall_macro": float(
                recall_score(
                    y_true,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_macro": float(
                f1_score(
                    y_true,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
        }

    @staticmethod
    def create_comparison(results):
        comparison = pd.DataFrame(results).T
        comparison.index.name = "model"

        return comparison.sort_values(
            "f1_macro",
            ascending=False,
        )