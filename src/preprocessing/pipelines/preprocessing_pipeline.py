
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.preprocessing.cleaning.text_cleaner import TextCleaner
from src.preprocessing.normalization.text_normalizer import (
    TextNormalizer,
)
from src.preprocessing.tokenization.text_tokenizer import (
    TextTokenizer,
)
from src.preprocessing.linguistic.linguistic_processor import (
    LinguisticProcessor,
)
from src.preprocessing.pipelines.preprocessing_report import (
    PreprocessingReport,
)


logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """End-to-end customer feedback preprocessing pipeline."""

    def __init__(
        self,
        config_path: str = "configs/preprocessing_config.yaml",
    ) -> None:
        self.project_root = Path(__file__).resolve().parents[3]

        path = Path(config_path)

        if not path.is_absolute():
            path = self.project_root / path

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.config = config["preprocessing"]

        self.cleaner = TextCleaner(
            self.config.get("cleaning", {})
        )

        self.normalizer = TextNormalizer(
            self.config.get("normalization", {})
        )

        self.tokenizer = TextTokenizer(
            self.config.get("tokenization", {})
        )

        self.linguistic_processor = LinguisticProcessor(
            self.config.get("linguistic", {})
        )

        self.report_generator = PreprocessingReport()

    def _validate_input(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        text_column = self.config["input"]["text_column"]

        if text_column not in dataframe.columns:
            raise ValueError(
                f"Required text column '{text_column}' is missing."
            )

        if dataframe.empty:
            raise ValueError("Input dataset is empty.")

    def transform_text(
        self,
        value: Any,
    ) -> dict[str, Any]:
        if pd.isna(value):
            original = ""
        elif isinstance(value, str):
            original = value
        else:
            original = str(value)

        cleaned = self.cleaner.clean(original)

        normalized = self.normalizer.normalize(cleaned)

        tokens = self.tokenizer.tokenize(normalized)

        linguistic = self.linguistic_processor.process(tokens)

        return {
            "cleaned_text": cleaned,
            "normalized_text": normalized,
            "tokens": tokens,
            "model_text": normalized,
            "filtered_tokens": linguistic["filtered_tokens"],
            "stemmed_tokens": linguistic["stemmed_tokens"],
            "lemmatized_tokens": linguistic["lemmatized_tokens"],
        }

    def transform(
        self,
        dataframe: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        self._validate_input(dataframe)

        result = dataframe.copy(deep=True)

        text_column = self.config["input"]["text_column"]

        transformed = result[text_column].apply(
            self.transform_text
        )

        transformed_dataframe = pd.DataFrame(
            transformed.tolist(),
            index=result.index,
        )

        for column in transformed_dataframe.columns:
            result[column] = transformed_dataframe[column]

        empty_mask = (
            result["cleaned_text"]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
        )

        if self.config["validation"].get(
            "drop_empty_after_cleaning",
            True,
        ):
            rejected = result.loc[empty_mask].copy()
            valid = result.loc[~empty_mask].copy()
        else:
            rejected = result.iloc[0:0].copy()
            valid = result.copy()

        minimum_length = self.config["validation"].get(
            "minimum_text_length",
            1,
        )

        maximum_length = self.config["validation"].get(
            "maximum_text_length",
            20000,
        )

        length_mask = (
            valid["normalized_text"].str.len().ge(minimum_length)
            & valid["normalized_text"].str.len().le(maximum_length)
        )

        length_rejected = valid.loc[~length_mask].copy()

        if not length_rejected.empty:
            length_rejected["preprocessing_errors"] = (
                "Normalized text length outside configured limits"
            )

            rejected = pd.concat(
                [rejected, length_rejected],
                ignore_index=False,
            )

        valid = valid.loc[length_mask].copy()

        if not rejected.empty and "preprocessing_errors" not in rejected:
            rejected["preprocessing_errors"] = (
                "Empty text after cleaning"
            )
        elif not rejected.empty:
            rejected["preprocessing_errors"] = (
                rejected["preprocessing_errors"].fillna(
                    "Empty text after cleaning"
                )
            )

        report = self.report_generator.generate(
            original=result[text_column],
            cleaned=result["cleaned_text"],
            normalized=result["normalized_text"],
            tokens=result["tokens"],
        )

        report["valid_records"] = int(len(valid))
        report["rejected_records"] = int(len(rejected))
        report["preprocessing_version"] = self.config["version"]

        logger.info(
            "Preprocessing completed: total=%s valid=%s rejected=%s",
            len(result),
            len(valid),
            len(rejected),
        )

        return valid, rejected, report

    def transform_file(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        input_file = Path(input_path)

        if not input_file.is_absolute():
            input_file = self.project_root / input_file

        if not input_file.exists() or not input_file.is_file():
            raise FileNotFoundError(
                f"Input file not found: {input_file}"
            )

        if input_file.suffix.lower() != ".csv":
            raise ValueError(
                "This pipeline file interface currently accepts CSV files."
            )

        dataframe = pd.read_csv(input_file)

        valid, rejected, report = self.transform(dataframe)

        output_directory = (
            self.project_root
            / self.config["directories"]["processed"]
        )

        rejected_directory = (
            self.project_root
            / self.config["directories"]["rejected"]
        )

        output_directory.mkdir(parents=True, exist_ok=True)
        rejected_directory.mkdir(parents=True, exist_ok=True)

        if output_path is None:
            valid_path = (
                output_directory
                / f"{input_file.stem}_preprocessed.csv"
            )
        else:
            valid_path = Path(output_path)

            if not valid_path.is_absolute():
                valid_path = self.project_root / valid_path

            valid_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        rejected_path = (
            rejected_directory
            / f"{input_file.stem}_preprocessing_rejected.csv"
        )

        valid.to_csv(
            valid_path,
            index=False,
            encoding="utf-8",
        )

        rejected.to_csv(
            rejected_path,
            index=False,
            encoding="utf-8",
        )

        report_directory = (
            self.project_root
            / self.config["directories"]["reports"]
        )

        report_directory.mkdir(parents=True, exist_ok=True)

        report_path = (
            report_directory
            / f"{input_file.stem}_preprocessing_report.json"
        )

        self.report_generator.save_json(
            report,
            report_path,
        )

        self.report_generator.save_csv(
            report,
            report_path.with_suffix(".csv"),
        )

        return {
            "success": True,
            "input_file": str(input_file),
            "valid_file": str(valid_path),
            "rejected_file": str(rejected_path),
            "report_file": str(report_path),
            **report,
        }
