
"""Classification metrics for NLP model comparison."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class ClassificationMetrics:
    """Calculate classification metrics and class-wise results."""

    @staticmethod
    def calculate(
        y_true: list[str],
        y_pred: list[str],
    ) -> dict[str, Any]:
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred lengths do not match.")

        if not y_true:
            raise ValueError("Cannot evaluate an empty dataset.")

        labels = sorted(set(y_true) | set(y_pred))

        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )

        return {
            "sample_count": len(y_true),
            "labels": labels,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(
                precision_score(
                    y_true, y_pred, average="macro", zero_division=0
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_true, y_pred, average="macro", zero_division=0
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_true, y_pred, average="macro", zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_true, y_pred, average="weighted", zero_division=0
                )
            ),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
        }

    @staticmethod
    def expected_calibration_error(
        y_true: list[str],
        y_pred: list[str],
        confidence: list[float],
        bins: int = 10,
    ) -> float:
        """Calculate ECE using confidence in the predicted class."""
        if not (len(y_true) == len(y_pred) == len(confidence)):
            raise ValueError("Input arrays must have equal lengths.")

        if not y_true:
            raise ValueError("Cannot calculate ECE on empty data.")

        if bins < 1:
            raise ValueError("bins must be at least 1.")

        actual = np.asarray(y_true)
        predicted = np.asarray(y_pred)
        confidence_array = np.asarray(confidence, dtype=float)

        if not np.isfinite(confidence_array).all():
            raise ValueError("Confidence values must be finite.")

        if ((confidence_array < 0) | (confidence_array > 1)).any():
            raise ValueError("Confidence must be between 0 and 1.")

        correct = (actual == predicted).astype(float)
        edges = np.linspace(0, 1, bins + 1)
        ece = 0.0

        for index in range(bins):
            if index == bins - 1:
                mask = (
                    (confidence_array >= edges[index])
                    & (confidence_array <= edges[index + 1])
                )
            else:
                mask = (
                    (confidence_array >= edges[index])
                    & (confidence_array < edges[index + 1])
                )

            if mask.any():
                accuracy = correct[mask].mean()
                average_confidence = confidence_array[mask].mean()
                ece += (
                    mask.mean()
                    * abs(accuracy - average_confidence)
                )

        return float(ece)
