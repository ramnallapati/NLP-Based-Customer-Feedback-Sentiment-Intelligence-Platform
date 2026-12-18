
"""Train and evaluate independent emotion and topic classifiers."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.nlp.intelligence.label_schema import (
    EMOTION_LABELS,
    TOPIC_LABELS,
    normalize_label,
    validate_labels,
)


class IntelligenceTrainer:
    """Train, validate and test Phase 10 intelligence models."""

    def __init__(self, config_path: str | Path) -> None:
        self.project_root = Path(__file__).resolve().parents[2]

        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = Path.cwd() / config_path

        if not config_path.exists():
            raise FileNotFoundError(
                f"Config not found: {config_path}"
            )

        with config_path.open("r", encoding="utf-8") as file:
            self.config: dict[str, Any] = yaml.safe_load(file)

        self.settings = self.config["phase10"]
        self.random_state = int(self.settings["random_state"])

    def _create_model(self) -> Pipeline:
        model_config = self.settings["model"]

        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=int(
                            model_config["max_features"]
                        ),
                        ngram_range=tuple(
                            model_config["ngram_range"]
                        ),
                        min_df=int(model_config["min_df"]),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=int(model_config["max_iter"]),
                        class_weight=model_config["class_weight"],
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def _load_training_data(
        self,
        dataframe: pd.DataFrame,
        text_column: str,
        label_column: str,
        allowed_labels: set[str],
    ) -> pd.DataFrame:

        required = {
            "feedback_id",
            text_column,
            label_column,
        }

        missing = required - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        data = dataframe[
            ["feedback_id", text_column, label_column]
        ].copy()

        data["feedback_id"] = (
            data["feedback_id"].astype("string").str.strip()
        )

        data[text_column] = (
            data[text_column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        data[label_column] = (
            data[label_column].apply(normalize_label)
        )

        data = data[
            data["feedback_id"].notna()
            & (data["feedback_id"] != "")
            & (data[text_column] != "")
            & (data[label_column] != "")
        ].copy()

        if data.empty:
            raise ValueError(
                f"No annotated records available for {label_column}."
            )

        if data["feedback_id"].duplicated().any():
            raise ValueError(
                f"Duplicate feedback_id values found for {label_column}."
            )

        validate_labels(
            data[label_column].tolist(),
            allowed_labels,
            label_column,
        )

        counts = data[label_column].value_counts()

        minimum = int(
            self.settings["model"]["min_samples_per_class"]
        )

        insufficient = counts[counts < minimum]

        if not insufficient.empty:
            raise ValueError(
                f"Insufficient samples for {label_column}: "
                f"{insufficient.to_dict()}"
            )

        # Three partitions require at least three examples per class.
        if (counts < 3).any():
            raise ValueError(
                f"Every {label_column} class needs at least "
                f"3 examples for train/validation/test splitting. "
                f"Counts: {counts.to_dict()}"
            )

        return data.reset_index(drop=True)

    def _split_data(
        self,
        dataframe: pd.DataFrame,
        label_column: str,
    ):
        """Create approximately 70/15/15 stratified partitions."""

        test_size = 0.15
        validation_fraction_of_remaining = (
            0.15 / 0.85
        )

        train_validation, test_data = train_test_split(
            dataframe,
            test_size=test_size,
            random_state=self.random_state,
            stratify=dataframe[label_column],
        )

        train_data, validation_data = train_test_split(
            train_validation,
            test_size=validation_fraction_of_remaining,
            random_state=self.random_state,
            stratify=train_validation[label_column],
        )

        # Check that no feedback record appears in multiple partitions.
        train_ids = set(train_data["feedback_id"])
        validation_ids = set(validation_data["feedback_id"])
        test_ids = set(test_data["feedback_id"])

        if (
            train_ids & validation_ids
            or train_ids & test_ids
            or validation_ids & test_ids
        ):
            raise RuntimeError(
                "Data leakage detected between Phase 10 partitions."
            )

        return (
            train_data.reset_index(drop=True),
            validation_data.reset_index(drop=True),
            test_data.reset_index(drop=True),
        )

    @staticmethod
    def _save_predictions(
        model,
        dataframe: pd.DataFrame,
        text_column: str,
        label_column: str,
        output_path: Path,
    ) -> None:

        texts = dataframe[text_column].tolist()

        predictions = model.predict(texts)
        probabilities = model.predict_proba(texts)

        confidence = probabilities.max(axis=1)

        result = pd.DataFrame(
            {
                "sample_id": dataframe["feedback_id"].astype(str),
                "text": texts,
                "y_true": dataframe[label_column].astype(str),
                "y_pred": predictions.astype(str),
                "confidence": confidence.astype(float),
            }
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result.to_csv(output_path, index=False)

        print(
            f"Saved predictions: {output_path} "
            f"({len(result)} records)"
        )

    def train_task(
        self,
        dataframe: pd.DataFrame,
        task_name: str,
        text_column: str,
        label_column: str,
        allowed_labels: set[str],
    ) -> dict[str, Any]:

        data = self._load_training_data(
            dataframe,
            text_column,
            label_column,
            allowed_labels,
        )

        train_data, validation_data, test_data = (
            self._split_data(data, label_column)
        )

        X_train = train_data[text_column]
        y_train = train_data[label_column]

        model = self._create_model()
        model.fit(X_train, y_train)

        output_config = self.settings["output"]

        model_dir = Path(output_config["model_dir"])
        report_dir = Path(output_config["report_dir"])

        model_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

        model_path = (
            model_dir / f"{task_name}_classifier.joblib"
        )

        joblib.dump(model, model_path)

        validation_path = (
            Path("data/evaluation/phase11")
            / task_name
            / f"validation_{task_name}.csv"
        )

        test_path = (
            Path("data/evaluation/phase11")
            / task_name
            / f"test_{task_name}.csv"
        )

        self._save_predictions(
            model,
            validation_data,
            text_column,
            label_column,
            validation_path,
        )

        self._save_predictions(
            model,
            test_data,
            text_column,
            label_column,
            test_path,
        )

        test_predictions = model.predict(
            test_data[text_column]
        )

        metrics = {
            "task": task_name,
            "training_rows": len(train_data),
            "validation_rows": len(validation_data),
            "test_rows": len(test_data),
            "accuracy": float(
                accuracy_score(
                    test_data[label_column],
                    test_predictions,
                )
            ),
            "macro_f1": float(
                f1_score(
                    test_data[label_column],
                    test_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    test_data[label_column],
                    test_predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "class_distribution": {
                str(key): int(value)
                for key, value in data[label_column]
                .value_counts()
                .items()
            },
            "test_classification_report": classification_report(
                test_data[label_column],
                test_predictions,
                output_dict=True,
                zero_division=0,
            ),
        }

        report_path = (
            report_dir / f"{task_name}_metrics.json"
        )

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(metrics, file, indent=4)

        return {
            "model_path": str(model_path),
            "report_path": str(report_path),
            "metrics": metrics,
        }

    def train(
        self,
        annotation_file: str | Path,
    ) -> dict[str, Any]:

        path = Path(annotation_file)

        if not path.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {path}"
            )

        dataframe = pd.read_csv(path)

        input_config = self.settings["input"]
        text_column = input_config["text_column"]

        results = {}

        if self.settings["emotion"]["enabled"]:
            results["emotion"] = self.train_task(
                dataframe=dataframe,
                task_name="emotion",
                text_column=text_column,
                label_column=input_config["emotion_column"],
                allowed_labels=EMOTION_LABELS,
            )

        if self.settings["topic"]["enabled"]:
            results["topic"] = self.train_task(
                dataframe=dataframe,
                task_name="topic",
                text_column=text_column,
                label_column=input_config["topic_column"],
                allowed_labels=TOPIC_LABELS,
            )

        return results
