
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load and standardize customer feedback datasets."""

    CANONICAL_COLUMNS = [
        "feedback_id",
        "customer_id",
        "product_id",
        "review_text",
        "rating",
        "sentiment",
        "source",
        "created_at",
    ]

    def __init__(self, config_path: str | Path = "configs/data_config.yaml"):
        self.project_root = Path(__file__).resolve().parents[3]
        config_file = Path(config_path)

        if not config_file.is_absolute():
            config_file = self.project_root / config_file

        if not config_file.is_file():
            raise FileNotFoundError(
                f"Dataset configuration not found: {config_file}"
            )

        with config_file.open("r", encoding="utf-8") as file:
            self.config: dict[str, Any] = yaml.safe_load(file) or {}

        self.aliases = self.config.get("schema", {}).get(
            "column_aliases", {}
        )

        self.supported_extensions = set(
            self.config.get("dataset", {}).get(
                "supported_extensions",
                [".csv", ".xlsx", ".xls", ".json", ".jsonl"],
            )
        )

        self.max_file_size_bytes = (
            self.config.get("dataset", {}).get("max_file_size_mb", 500)
            * 1024
            * 1024
        )

    @staticmethod
    def normalize_column_name(name: str) -> str:
        """Normalize a source column name."""
        return (
            str(name)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

    def _read_file(self, file_path: Path) -> pd.DataFrame:
        """Read a supported dataset format."""

        extension = file_path.suffix.lower()

        if extension == ".csv":
            try:
                dataframe =  pd.read_csv(
                    file_path,
                    encoding="utf-8-sig",
                    low_memory=False,
                )
                dataframe = dataframe[:15000]
                return dataframe
            except UnicodeDecodeError as exc:
                raise ValueError(
                    "CSV encoding is not UTF-8. "
                    "Please convert the file to UTF-8."
                ) from exc

        if extension in {".xlsx", ".xls"}:
            return pd.read_excel(file_path)

        if extension == ".json":
            with file_path.open("r", encoding="utf-8-sig") as file:
                data = json.load(file)

            if isinstance(data, list):
                return pd.DataFrame(data)

            if isinstance(data, dict):
                records = data.get("data", data.get("reviews", data))

                if isinstance(records, list):
                    return pd.DataFrame(records)

                if isinstance(records, dict):
                    return pd.DataFrame(records)

            raise ValueError(
                "Unsupported JSON structure. "
                "Expected a list of records or a data/reviews array."
            )

        if extension == ".jsonl":
            return pd.read_json(
                file_path,
                lines=True,
                encoding="utf-8",
            )

        raise ValueError(
            f"Unsupported file extension: {extension}"
        )

    def _validate_file(self, file_path: Path) -> None:
        """Validate file existence, extension and size."""

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset file does not exist: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError("Dataset path must point to a file.")

        if file_path.suffix.lower() not in self.supported_extensions:
            raise ValueError(
                f"Unsupported file format: {file_path.suffix}"
            )

        if file_path.stat().st_size == 0:
            raise ValueError("Dataset file is empty.")

        if file_path.stat().st_size > self.max_file_size_bytes:
            raise ValueError(
                "Dataset exceeds the configured maximum file size."
            )

    def _standardize_columns(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Map source columns into canonical column names."""

        dataframe = dataframe.copy()

        normalized_columns = [
            self.normalize_column_name(column)
            for column in dataframe.columns
        ]

        if len(normalized_columns) != len(set(normalized_columns)):
            raise ValueError(
                "Duplicate column names found after normalization."
            )

        dataframe.columns = normalized_columns

        rename_mapping: dict[str, str] = {}

        for canonical_name, aliases in self.aliases.items():
            accepted_names = {
                self.normalize_column_name(alias)
                for alias in aliases
            }

            if canonical_name in dataframe.columns:
                source_column = canonical_name
            else:
                matches = [
                    column
                    for column in dataframe.columns
                    if column in accepted_names
                ]

                source_column = matches[0] if matches else None

            if source_column is not None:
                rename_mapping[source_column] = canonical_name

        dataframe = dataframe.rename(columns=rename_mapping)

        required_columns = self.config.get(
            "schema", {}
        ).get("required_columns", ["review_text"])

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Required columns missing: {missing_columns}. "
                f"Available columns: {list(dataframe.columns)}"
            )

        return dataframe

    @staticmethod
    def _generate_feedback_id(
        source: str,
        row_index: Any,
        review_text: str,
    ) -> str:
        """Generate a deterministic identifier."""

        raw_value = f"{source}:{row_index}:{review_text}"

        return hashlib.sha256(
            raw_value.encode("utf-8")
        ).hexdigest()[:32]

    def _standardize_data(
        self,
        dataframe: pd.DataFrame,
        source_name: str,
    ) -> pd.DataFrame:
        """Standardize feedback data types and fields."""

        dataframe = dataframe.copy()

        for column in self.CANONICAL_COLUMNS:
            if column not in dataframe.columns:
                dataframe[column] = pd.NA

        dataframe["review_text"] = dataframe[
            "review_text"
        ].astype("string")

        for column in ["customer_id", "product_id"]:
            dataframe[column] = dataframe[column].astype("string")

        dataframe["rating"] = pd.to_numeric(
            dataframe["rating"],
            errors="coerce",
        )

        dataframe["sentiment"] = (
            dataframe["sentiment"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        dataframe["source"] = (
            dataframe["source"]
            .fillna(source_name)
            .astype("string")
            .str.strip()
        )

        dataframe["created_at"] = pd.to_datetime(
            dataframe["created_at"],
            errors="coerce",
            utc=True,
        )
        
        # Standardize feedback_id to string before assigning values.
        # This supports both numeric IDs and generated string IDs.
        if "feedback_id" not in dataframe.columns:
            dataframe["feedback_id"] = pd.Series(
                pd.NA,
                index=dataframe.index,
                dtype="string",
            )
        else:
            dataframe["feedback_id"] = dataframe["feedback_id"].astype("string")

        existing_ids = dataframe["feedback_id"].notna()

        dataframe.loc[existing_ids, "feedback_id"] = (
            dataframe.loc[existing_ids, "feedback_id"]
            .astype("string")
            .str.strip()
        )

        missing_ids = dataframe["feedback_id"].isna() | (
            dataframe["feedback_id"].astype("string").str.strip() == ""
        )

        for index in dataframe.index[missing_ids]:
            text_value = dataframe.at[index, "review_text"]

            safe_text = (
                str(text_value)
                if pd.notna(text_value)
                else ""
            )

            dataframe.at[index, "feedback_id"] = (
                self._generate_feedback_id(
                    source_name,
                    index,
                    safe_text,
                )
            )

        return dataframe[self.CANONICAL_COLUMNS].reset_index(drop=True)

    def load(self, file_path: str | Path) -> pd.DataFrame:
        """Load and standardize a customer feedback dataset."""

        path = Path(file_path)

        if not path.is_absolute():
            path = self.project_root / path

        self._validate_file(path)

        logger.info("Loading dataset: %s", path.name)

        dataframe = self._read_file(path)

        if dataframe.empty:
            raise ValueError("Dataset contains no records.")

        dataframe = self._standardize_columns(dataframe)

        dataframe = self._standardize_data(
            dataframe,
            source_name=path.stem,
        )

        logger.info(
            "Dataset loaded successfully: %s rows, %s columns",
            len(dataframe),
            len(dataframe.columns),
        )

        return dataframe
