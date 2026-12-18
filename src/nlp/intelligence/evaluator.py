
"""Evaluation helpers for Phase 10."""

from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


class IntelligenceEvaluator:
    """Generate metrics and confusion matrices for a classification task."""

    @staticmethod
    def evaluate(
        y_true: list[str],
        y_pred: list[str],
        labels: list[str] | None = None,
    ) -> dict[str, Any]:
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have equal lengths.")

        if not y_true:
            raise ValueError("Evaluation data cannot be empty.")

        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        matrix = confusion_matrix(y_true, y_pred, labels=labels)

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "classification_report": report,
            "confusion_matrix": pd.DataFrame(
                matrix,
                index=labels,
                columns=labels,
            ),
        }
