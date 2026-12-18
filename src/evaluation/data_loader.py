
"""Load and validate standardized model prediction files."""

from pathlib import Path
from typing import Any

import pandas as pd


class EvaluationDataLoader:
    """Read validation and test predictions for model evaluation."""

    REQUIRED_COLUMNS = {
        "sample_id",
        "text",
        "y_true",
        "y_pred",
    }

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.columns = config["phase11"]["columns"]

    def load_file(self, file_path: str | Path) -> pd.DataFrame:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Prediction file does not exist: {path}"
            )

        dataframe = pd.read_csv(path)

        mapping = {
            self.columns["sample_id"]: "sample_id",
            self.columns["text"]: "text",
            self.columns["true_label"]: "y_true",
            self.columns["predicted_label"]: "y_pred",
        }

        confidence_column = self.columns.get("confidence")
        if confidence_column and confidence_column in dataframe.columns:
            mapping[confidence_column] = "confidence"

        missing = set(mapping) - set(dataframe.columns)
        if missing:
            raise ValueError(
                f"Missing prediction columns in {path}: {sorted(missing)}"
            )

        dataframe = dataframe.rename(columns=mapping)

        dataframe["sample_id"] = dataframe["sample_id"].astype(str)
        dataframe["text"] = dataframe["text"].fillna("").astype(str)
        dataframe["y_true"] = dataframe["y_true"].astype(str).str.strip()
        dataframe["y_pred"] = dataframe["y_pred"].astype(str).str.strip()

        if dataframe.empty:
            raise ValueError(f"Prediction file is empty: {path}")

        if dataframe["sample_id"].duplicated().any():
            raise ValueError(
                f"Duplicate sample_id values found in {path}"
            )

        if (
            dataframe["y_true"].eq("").any()
            or dataframe["y_pred"].eq("").any()
        ):
            raise ValueError(
                f"Empty labels found in prediction file: {path}"
            )

        if "confidence" in dataframe.columns:
            dataframe["confidence"] = pd.to_numeric(
                dataframe["confidence"],
                errors="coerce",
            )

            valid = dataframe["confidence"].dropna()
            if not valid.between(0, 1).all():
                raise ValueError(
                    f"Confidence values must be between 0 and 1: {path}"
                )

        return dataframe

    def load_candidates(self) -> list[dict[str, Any]]:
        candidates = self.config["phase11"]["input"]["candidates"]
        loaded: list[dict[str, Any]] = []

        for candidate in candidates:
            validation = self.load_file(candidate["validation_file"])
            test = self.load_file(candidate["test_file"])

            loaded.append(
                {
                    "task": candidate["task"],
                    "model_name": candidate["model_name"],
                    "validation": validation,
                    "test": test,
                }
            )

        return loaded
