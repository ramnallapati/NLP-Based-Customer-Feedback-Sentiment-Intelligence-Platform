
"""Analyze misclassified customer feedback."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix


class EvaluationErrorAnalyzer:
    """Create error-analysis reports from prediction data."""

    def analyze(
        self,
        dataframe: pd.DataFrame,
        output_dir: str | Path,
    ) -> dict[str, str]:
        required = {"sample_id", "text", "y_true", "y_pred"}
        missing = required - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"Missing columns for error analysis: {sorted(missing)}"
            )

        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        data = dataframe.copy()
        data["is_correct"] = data["y_true"] == data["y_pred"]

        errors = data.loc[~data["is_correct"]].copy()
        errors["error_type"] = (
            errors["y_true"].astype(str)
            + "_predicted_as_"
            + errors["y_pred"].astype(str)
        )

        error_counts = (
            errors.groupby(["y_true", "y_pred"])
            .size()
            .reset_index(name="error_count")
            .sort_values("error_count", ascending=False)
        )

        labels = sorted(
            set(data["y_true"]) | set(data["y_pred"])
        )
        matrix = confusion_matrix(
            data["y_true"],
            data["y_pred"],
            labels=labels,
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=labels,
            columns=labels,
        )
        matrix_df.index.name = "actual_label"
        matrix_df.columns.name = "predicted_label"

        errors_path = output / "misclassified_feedback.csv"
        counts_path = output / "error_counts.csv"
        matrix_path = output / "confusion_matrix.csv"

        errors.to_csv(errors_path, index=False)
        error_counts.to_csv(counts_path, index=False)
        matrix_df.to_csv(matrix_path)

        return {
            "misclassified_feedback": str(errors_path),
            "error_counts": str(counts_path),
            "confusion_matrix": str(matrix_path),
        }
