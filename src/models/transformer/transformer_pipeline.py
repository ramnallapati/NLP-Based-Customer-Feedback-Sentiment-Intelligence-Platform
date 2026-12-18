
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.models.transformer.transformer_dataset import SentimentDataset
from src.models.transformer.transformer_evaluator import (
    TransformerEvaluator,
)
from src.models.transformer.transformer_model import (
    TransformerModelFactory,
)
from src.models.transformer.transformer_trainer import (
    TransformerTrainer,
)

class TransformerPipeline:
    """End-to-end BERT and DistilBERT training pipeline."""

    LABEL_CANDIDATES = [
        "sentiment_label",
        "sentiment",
        "label",
        "target",
    ]

    def __init__(self, config_path="configs/transformer_config.yaml"):
        self.project_root = Path(__file__).resolve().parents[3]

        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = self.project_root / config_path

        with config_path.open("r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.settings = self.config["phase8"]

        self.data_dir = (
            self.project_root / self.settings["input"]["data_dir"]
        )
        self.model_dir = (
            self.project_root / self.settings["output"]["model_dir"]
        )
        self.report_dir = (
            self.project_root / self.settings["output"]["report_dir"]
        )

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.evaluator = TransformerEvaluator()

    def _set_seed(self):
        seed = self.settings["random_state"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _load_csv(self, filename):
        path = self.data_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        return pd.read_csv(path)

    def _resolve_columns(self, train_df):
        column_config = self.settings["columns"]

        text_column = column_config["text"]
        if text_column not in train_df.columns:
            raise ValueError(
                f"Text column '{text_column}' not found. "
                f"Available columns: {list(train_df.columns)}"
            )

        configured_label = column_config.get("label", "auto")

        if configured_label != "auto":
            label_column = configured_label
        else:
            label_column = next(
                (
                    col for col in self.LABEL_CANDIDATES
                    if col in train_df.columns
                ),
                None,
            )

        if not label_column or label_column not in train_df.columns:
            raise ValueError(
                "Could not identify sentiment label column. "
                "Set phase8.columns.label in transformer_config.yaml."
            )

        return text_column, label_column

    @staticmethod
    def _prepare_dataframe(dataframe, text_column, label_column, name):
        if text_column not in dataframe.columns:
            raise ValueError(f"{name} dataset is missing {text_column}.")

        if label_column not in dataframe.columns:
            raise ValueError(f"{name} dataset is missing {label_column}.")

        result = dataframe.copy()

        result[text_column] = (
            result[text_column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        result[label_column] = (
            result[label_column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        if result[text_column].eq("").any():
            raise ValueError(
                f"{name} dataset contains empty text. "
                "Filter empty reviews before Transformer training."
            )

        if result[label_column].isna().any():
            raise ValueError(f"{name} dataset contains missing labels.")

        if result[label_column].eq("").any():
            raise ValueError(f"{name} dataset contains blank labels.")

        return result

    def _make_dataset(
        self,
        dataframe,
        text_column,
        label_column,
        label_to_id,
        tokenizer,
    ):
        labels = dataframe[label_column].map(label_to_id)

        if labels.isna().any():
            unknown = dataframe.loc[
                labels.isna(), label_column
            ].unique().tolist()

            raise ValueError(f"Unknown sentiment labels: {unknown}")

        return SentimentDataset(
            texts=dataframe[text_column].tolist(),
            labels=labels.astype(int).tolist(),
            tokenizer=tokenizer,
            max_length=self.settings["tokenizer"]["max_length"],
        )

    @staticmethod
    def _save_json(path, content):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(content, file, indent=4, default=str)

    def run(self):
        self._set_seed()

        input_config = self.settings["input"]

        train_df = self._load_csv(input_config["train_file"])
        validation_df = self._load_csv(input_config["validation_file"])
        test_df = self._load_csv(input_config["test_file"])

        text_column, label_column = self._resolve_columns(train_df)

        train_df = self._prepare_dataframe(
            train_df, text_column, label_column, "Training"
        )
        validation_df = self._prepare_dataframe(
            validation_df, text_column, label_column, "Validation"
        )
        test_df = self._prepare_dataframe(
            test_df, text_column, label_column, "Test"
        )

        label_names = sorted(train_df[label_column].unique().tolist())

        allowed_labels = self.settings["labels"].get("allowed", [])
        if allowed_labels:
            unexpected = sorted(set(label_names) - set(allowed_labels))
            if unexpected:
                raise ValueError(
                    f"Unexpected training labels: {unexpected}. "
                    f"Allowed labels: {allowed_labels}"
                )

        label_to_id = {
            label: index for index, label in enumerate(label_names)
        }
        id_to_label = {
            index: label for label, index in label_to_id.items()
        }

        self._save_json(
            self.report_dir / "label_mapping.json",
            {
                "label_to_id": label_to_id,
                "id_to_label": id_to_label,
            },
        )

        enabled_models = {
            name: details
            for name, details in self.settings["models"].items()
            if details["enabled"]
        }

        if not enabled_models:
            raise ValueError("No Transformer models are enabled.")

        print(f"Device: {self.device}")
        print(f"Text column: {text_column}")
        print(f"Label column: {label_column}")
        print(f"Labels: {label_names}")
        print(f"Training rows: {len(train_df)}")

        validation_results = {}
        model_paths = {}

        for model_name, model_config in enabled_models.items():
            print(f"\n========== Training {model_name} ==========")

            pretrained_name = model_config["pretrained_name"]

            tokenizer = TransformerModelFactory.load_tokenizer(
                pretrained_name
            )

            train_dataset = self._make_dataset(
                train_df,
                text_column,
                label_column,
                label_to_id,
                tokenizer,
            )
            validation_dataset = self._make_dataset(
                validation_df,
                text_column,
                label_column,
                label_to_id,
                tokenizer,
            )

            model = TransformerModelFactory.load_model(
                pretrained_name,
                num_labels=len(label_names),
            )

            model.config.id2label = id_to_label
            model.config.label2id = label_to_id
            model.to(self.device)

            model_path = self.model_dir / model_name
            model_paths[model_name] = model_path

            trainer = TransformerTrainer(
                model=model,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                config=self.config,
                device=self.device,
            )

            training_result = trainer.train(model_path)

            tokenizer.save_pretrained(model_path)

            self._save_json(
                self.report_dir / f"{model_name}_training_history.json",
                training_result,
            )

            validation_results[model_name] = {
                "best_epoch": training_result["best_epoch"],
                "validation_f1_macro": (
                    training_result["best_validation_f1"]
                ),
            }

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        comparison = pd.DataFrame(validation_results).T
        comparison.index.name = "model"
        comparison = comparison.sort_values(
            "validation_f1_macro",
            ascending=False,
        )

        comparison.to_csv(
            self.report_dir / "transformer_validation_comparison.csv"
        )

        best_model_name = str(comparison.index[0])
        best_model_path = model_paths[best_model_name]

        self._save_json(
            self.report_dir / "best_transformer_model.json",
            {
                "model_name": best_model_name,
                "model_path": str(best_model_path),
                "selection_metric": "validation_f1_macro",
                "validation_f1_macro": float(
                    comparison.iloc[0]["validation_f1_macro"]
                ),
            },
        )

        print(f"\nBest Transformer: {best_model_name}")

        # Load only the selected checkpoint for final test evaluation.
        best_tokenizer = TransformerModelFactory.load_tokenizer(
            str(best_model_path)
        )
        best_model = TransformerModelFactory.load_model(
            str(best_model_path),
            num_labels=len(label_names),
        )
        best_model.to(self.device)

        test_dataset = self._make_dataset(
            test_df,
            text_column,
            label_column,
            label_to_id,
            best_tokenizer,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.settings["training"]["eval_batch_size"],
            shuffle=False,
            num_workers=self.settings["training"]["num_workers"],
        )

        y_true, y_pred = self.evaluator.predict(
            best_model,
            test_loader,
            self.device,
        )

        test_metrics = self.evaluator.calculate_metrics(
            y_true,
            y_pred,
        )

        self._save_json(
            self.report_dir / "final_test_metrics.json",
            test_metrics,
        )

        self.evaluator.save_report(
            y_true,
            y_pred,
            label_names,
            self.report_dir / "classification_report.json",
        )

        if self.settings["output"]["save_confusion_matrix"]:
            self.evaluator.save_confusion_matrix(
                y_true,
                y_pred,
                label_names,
                self.report_dir / "confusion_matrix.png",
            )

        if self.settings["output"]["save_test_predictions"]:
            self.evaluator.save_predictions(
                y_true,
                y_pred,
                label_names,
                self.report_dir / "test_predictions.csv",
            )

        print("\n========== PHASE 8 FINAL RESULTS ==========")
        print(f"Best Transformer: {best_model_name}")

        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\nPhase 8 completed successfully.")

        return {
            "best_model": best_model_name,
            "validation_results": validation_results,
            "test_results": test_metrics,
        }