
"""Bootstrap confidence intervals for classification metrics."""

import numpy as np
from sklearn.metrics import f1_score


class BootstrapEvaluator:
    """Estimate uncertainty around macro F1 using bootstrap sampling."""

    def __init__(
        self,
        iterations: int = 1000,
        confidence_level: float = 0.95,
        random_state: int = 42,
    ) -> None:
        if iterations < 100:
            raise ValueError("Use at least 100 bootstrap iterations.")

        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1.")

        self.iterations = iterations
        self.confidence_level = confidence_level
        self.random_state = random_state

    def macro_f1_interval(
        self,
        y_true: list[str],
        y_pred: list[str],
    ) -> dict[str, float]:
        if len(y_true) != len(y_pred):
            raise ValueError("Input arrays must have equal lengths.")

        if len(y_true) < 2:
            raise ValueError("At least two records are required.")

        actual = np.asarray(y_true)
        predicted = np.asarray(y_pred)
        rng = np.random.default_rng(self.random_state)
        scores: list[float] = []

        for _ in range(self.iterations):
            indices = rng.integers(0, len(actual), size=len(actual))

            score = f1_score(
                actual[indices],
                predicted[indices],
                average="macro",
                zero_division=0,
            )
            scores.append(float(score))

        alpha = (1 - self.confidence_level) / 2

        return {
            "estimate": float(
                f1_score(
                    actual,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            ),
            "lower_bound": float(np.quantile(scores, alpha)),
            "upper_bound": float(np.quantile(scores, 1 - alpha)),
            "confidence_level": self.confidence_level,
            "iterations": float(self.iterations),
        }
