
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)


class ModelEvaluator:
    """Evaluate trained sentiment classification models."""

    @staticmethod
    def evaluate_model(model, X, y_true) -> dict:
        predictions = model.predict(X)

        return {
            "accuracy": float(accuracy_score(y_true, predictions)),
            "precision_macro": float(
                precision_score(
                    y_true, predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall_macro": float(
                recall_score(
                    y_true, predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_macro": float(
                f1_score(
                    y_true, predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "predictions": predictions,
        }

    @staticmethod
    def save_classification_report(
        y_true,
        predictions,
        output_path: str | Path,
    ) -> None:
        report = classification_report(
            y_true,
            predictions,
            output_dict=True,
            zero_division=0,
        )

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

    @staticmethod
    def save_confusion_matrix(
        y_true,
        predictions,
        labels,
        output_path: str | Path,
        model_name: str,
    ) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        matrix = confusion_matrix(
            y_true,
            predictions,
            labels=labels,
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=labels,
        )

        fig, ax = plt.subplots(figsize=(7, 6))
        display.plot(
            ax=ax,
            cmap="Blues",
            values_format="d",
            colorbar=False,
        )
        ax.set_title(f"{model_name} - Confusion Matrix")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    @staticmethod
    def save_predictions(
        y_true,
        predictions,
        output_path: str | Path,
    ) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        pd.DataFrame({
            "actual_sentiment": list(y_true),
            "predicted_sentiment": list(predictions),
            "correct_prediction": (
                pd.Series(y_true).reset_index(drop=True)
                == pd.Series(predictions)
            ),
        }).to_csv(path, index=False)
