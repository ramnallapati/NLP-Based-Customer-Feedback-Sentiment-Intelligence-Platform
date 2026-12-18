
"""Select the best model for each task using validation metrics."""

from typing import Any


class ModelSelector:
    """Choose a model using validation results only."""

    SUPPORTED_METRICS = {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    }

    def __init__(
        self,
        metric: str = "macro_f1",
        higher_is_better: bool = True,
    ) -> None:
        if metric not in self.SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported selection metric: {metric}"
            )

        self.metric = metric
        self.higher_is_better = higher_is_better

    def select(
        self,
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not results:
            raise ValueError("No validation results to compare.")

        for result in results:
            if self.metric not in result["metrics"]:
                raise ValueError(
                    f"Missing selection metric '{self.metric}'."
                )

        ranked = sorted(
            results,
            key=lambda item: item["metrics"][self.metric],
            reverse=self.higher_is_better,
        )

        return {
            "selected_model": ranked[0]["model_name"],
            "selection_metric": self.metric,
            "selection_score": float(
                ranked[0]["metrics"][self.metric]
            ),
            "ranking": [
                {
                    "model_name": item["model_name"],
                    "score": float(item["metrics"][self.metric]),
                }
                for item in ranked
            ],
        }
