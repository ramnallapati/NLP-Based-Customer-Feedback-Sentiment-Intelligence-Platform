
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

class SentimentErrorAnalyzer:
    """Analyze incorrect sentiment predictions."""

    @staticmethod
    def analyze(
        dataframe,
        y_true,
        y_pred,
        text_column,
        output_dir,
        max_examples_per_class=100,
    ):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = dataframe.copy().reset_index(drop=True)

        results["actual_sentiment"] = list(y_true)
        results["predicted_sentiment"] = list(y_pred)
        results["is_correct"] = (
            results["actual_sentiment"]
            == results["predicted_sentiment"]
        )

        errors = results.loc[~results["is_correct"]].copy()

        errors.to_csv(
            output_dir / "misclassified_reviews.csv",
            index=False,
        )

        class_errors = (
            errors.groupby(
                ["actual_sentiment", "predicted_sentiment"]
            )
            .size()
            .reset_index(name="error_count")
            .sort_values("error_count", ascending=False)
        )

        class_errors.to_csv(
            output_dir / "class_confusion_errors.csv",
            index=False,
        )

        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).T.to_csv(
            output_dir / "error_analysis_classification_report.csv"
        )

        examples = (
            errors.groupby("actual_sentiment", group_keys=False)
            .head(max_examples_per_class)
        )

        examples[
            [
                text_column,
                "actual_sentiment",
                "predicted_sentiment",
            ]
        ].to_csv(
            output_dir / "error_examples.csv",
            index=False,
        )

        labels = sorted(set(y_true) | set(y_pred))
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )

        pd.DataFrame(
            matrix,
            index=labels,
            columns=labels,
        ).to_csv(output_dir / "confusion_matrix.csv")

        return {
            "total_reviews": int(len(results)),
            "correct_predictions": int(results["is_correct"].sum()),
            "incorrect_predictions": int(len(errors)),
            "error_rate": (
                float(len(errors) / len(results))
                if len(results)
                else 0.0
            ),
        }