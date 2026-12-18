
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)


class TransformerEvaluator:
    """Evaluate Transformer sentiment classification models."""

    @staticmethod
    def predict(model, dataloader, device):
        model.eval()

        predictions = []
        actuals = []

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                predicted = torch.argmax(
                    outputs.logits,
                    dim=1,
                )

                predictions.extend(predicted.cpu().tolist())
                actuals.extend(batch["labels"].tolist())

        return actuals, predictions

    @staticmethod
    def calculate_metrics(actuals, predictions):
        return {
            "accuracy": float(
                accuracy_score(actuals, predictions)
            ),
            "precision_macro": float(
                precision_score(
                    actuals,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall_macro": float(
                recall_score(
                    actuals,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_macro": float(
                f1_score(
                    actuals,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
        }

    @staticmethod
    def save_report(
        actuals,
        predictions,
        label_names,
        output_path,
    ):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        report = classification_report(
            actuals,
            predictions,
            labels=list(range(len(label_names))),
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )

        with path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

    @staticmethod
    def save_confusion_matrix(
        actuals,
        predictions,
        label_names,
        output_path,
    ):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        matrix = confusion_matrix(
            actuals,
            predictions,
            labels=list(range(len(label_names))),
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=label_names,
        )

        fig, ax = plt.subplots(figsize=(7, 6))
        display.plot(
            ax=ax,
            cmap="Blues",
            values_format="d",
            colorbar=False,
        )
        ax.set_title("Transformer Sentiment Confusion Matrix")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    @staticmethod
    def save_predictions(
        actuals,
        predictions,
        label_names,
        output_path,
    ):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        rows = []

        for actual, predicted in zip(actuals, predictions):
            rows.append({
                "actual_sentiment": label_names[actual],
                "predicted_sentiment": label_names[predicted],
                "correct_prediction": actual == predicted,
            })

        pd.DataFrame(rows).to_csv(path, index=False)
