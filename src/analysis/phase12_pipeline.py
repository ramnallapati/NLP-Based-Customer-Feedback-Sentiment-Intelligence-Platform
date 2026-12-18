
"""Phase 12: error analysis, annotation audit and class imbalance analysis."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


logger = logging.getLogger(__name__)


class Phase12Pipeline:
    """Analyze Phase 11 predictions and audit Phase 10 training annotations."""

    def __init__(self, config_path: str | Path):
        self.project_root = Path(__file__).resolve().parents[2]
        self.config_path = self._resolve(config_path)

        with self.config_path.open("r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.settings = self.config["phase12"]
        self.phase10_config = self.settings["phase10"]
        self.phase11_config = self.settings["phase11"]
        self.analysis_config = self.settings["analysis"]
        self.output_config = self.settings["output"]

        self.output_dir = self._resolve(
            self.output_config["report_dir"]
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.summary: dict[str, Any] = {
            "phase": 12,
            "project": "NLP Customer Feedback Intelligence",
            "analyses": {},
        }

    def _resolve(self, path: str | Path) -> Path:
        path = Path(path)
        if path.is_absolute():
            return path
        return self.project_root / path

    @staticmethod
    def _safe_name(value: str) -> str:
        return "".join(
            character if character.isalnum() or character in "_-" else "_"
            for character in value.lower()
        )

    def _read_csv(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

        return pd.read_csv(path)

    def _write_csv(self, dataframe: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(path, index=False)

    def _read_phase10_training_data(self) -> pd.DataFrame:
        path = self._resolve(self.phase10_config["training_file"])
        dataframe = self._read_csv(path)

        if dataframe.empty:
            raise ValueError(f"Phase 10 training data is empty: {path}")

        return dataframe

    # ---------------------------------------------------------
    # 12.1 - Phase 11 prediction error analysis
    # ---------------------------------------------------------

    def analyze_prediction_errors(self) -> None:
        report_dir = self._resolve(
            self.phase11_config["report_dir"]
        )

        if not report_dir.exists():
            raise FileNotFoundError(
                f"Phase 11 report directory not found: {report_dir}"
            )

        error_files = list(
            report_dir.glob(
                "*/**/error_analysis/misclassified_feedback.csv"
            )
        )

        if not error_files:
            raise FileNotFoundError(
                "No misclassified_feedback.csv files found "
                "inside the Phase 11 report directory."
            )

        output_dir = self.output_dir / "error_analysis"
        output_dir.mkdir(parents=True, exist_ok=True)

        overall_records = []
        task_summary = {}

        for file_path in error_files:
            relative = file_path.relative_to(report_dir)
            parts = relative.parts

            task = parts[0] if len(parts) > 0 else "unknown"
            model = parts[1] if len(parts) > 1 else "unknown"

            dataframe = self._read_csv(file_path)

            if dataframe.empty:
                continue

            required = {"y_true", "y_pred"}
            if not required.issubset(dataframe.columns):
                logger.warning(
                    "Skipping %s: expected columns %s",
                    file_path,
                    required,
                )
                continue

            dataframe = dataframe.copy()
            dataframe["task"] = task
            dataframe["model"] = model

            if "confidence" in dataframe.columns:
                dataframe["confidence"] = pd.to_numeric(
                    dataframe["confidence"],
                    errors="coerce",
                )
            else:
                dataframe["confidence"] = pd.NA

            dataframe["error_type"] = (
                dataframe["y_true"].astype(str)
                + " -> "
                + dataframe["y_pred"].astype(str)
            )

            self._write_csv(
                dataframe,
                output_dir / task / model / "misclassified_feedback.csv",
            )

            pair_counts = (
                dataframe.groupby(
                    ["y_true", "y_pred"],
                    dropna=False,
                )
                .size()
                .reset_index(name="error_count")
                .sort_values("error_count", ascending=False)
            )

            self._write_csv(
                pair_counts,
                output_dir / task / model / "error_pairs.csv",
            )

            task_summary[f"{task}/{model}"] = {
                "total_errors": int(len(dataframe)),
                "error_pairs": int(len(pair_counts)),
                "most_common_errors": pair_counts.head(10).to_dict(
                    orient="records"
                ),
            }

            overall_records.append(dataframe)

        if overall_records:
            combined = pd.concat(
                overall_records,
                ignore_index=True,
            )

            self._write_csv(
                combined,
                output_dir / "all_misclassified_feedback.csv",
            )

        self.summary["analyses"]["prediction_errors"] = task_summary

    # ---------------------------------------------------------
    # 12.2 - Annotation quality audit
    # ---------------------------------------------------------

    def audit_annotations(self, dataframe: pd.DataFrame) -> None:
        output_dir = self.output_dir / "annotation_audit"
        output_dir.mkdir(parents=True, exist_ok=True)

        id_column = self.phase10_config["id_column"]
        text_column = self.phase10_config["text_column"]

        required = [id_column, text_column]
        missing = [
            column for column in required
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"Phase 10 training data is missing required columns: {missing}"
            )

        audit = {
            "total_rows": int(len(dataframe)),
            "unique_ids": int(dataframe[id_column].nunique()),
            "duplicate_ids": int(dataframe[id_column].duplicated().sum()),
            "missing_ids": int(dataframe[id_column].isna().sum()),
            "missing_text": int(dataframe[text_column].isna().sum()),
            "empty_text": int(
                dataframe[text_column]
                .fillna("")
                .astype(str)
                .str.strip()
                .eq("")
                .sum()
            ),
            "duplicate_text": int(
                dataframe[text_column]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .duplicated()
                .sum()
            ),
        }

        duplicate_id_rows = dataframe[
            dataframe[id_column].duplicated(keep=False)
        ].copy()

        self._write_csv(
            duplicate_id_rows,
            output_dir / "duplicate_ids.csv",
        )

        normalized_text = (
            dataframe[text_column]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        duplicate_text_rows = dataframe[
            normalized_text.duplicated(keep=False)
        ].copy()

        self._write_csv(
            duplicate_text_rows,
            output_dir / "duplicate_text.csv",
        )

        task_columns = {
            "emotion": self.phase10_config["emotion_column"],
            "topic": self.phase10_config["topic_column"],
        }

        for task, column in task_columns.items():
            if column not in dataframe.columns:
                logger.warning(
                    "Skipping %s annotation audit: column '%s' not found.",
                    task,
                    column,
                )
                continue

            labels = dataframe[column].fillna("MISSING").astype(str)
            counts = labels.value_counts(dropna=False)

            distribution = counts.rename_axis("label").reset_index(
                name="count"
            )
            distribution["percentage"] = (
                distribution["count"] / len(dataframe) * 100
            ).round(2)

            self._write_csv(
                distribution,
                output_dir / f"{task}_label_distribution.csv",
            )

            threshold = int(
                self.analysis_config["minority_class_threshold"]
            )

            distribution["minority_class"] = (
                distribution["count"] < threshold
            )

            self._write_csv(
                distribution,
                output_dir / f"{task}_minority_classes.csv",
            )

            audit[f"{task}_class_count"] = int(len(counts))
            audit[f"{task}_minority_classes"] = distribution.loc[
                distribution["minority_class"],
                "label",
            ].tolist()

        with (output_dir / "annotation_audit.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(audit, file, indent=4, default=str)

        self.summary["analyses"]["annotation_audit"] = audit

    # ---------------------------------------------------------
    # 12.3 - Class imbalance analysis
    # ---------------------------------------------------------

    def analyze_imbalance(self, dataframe: pd.DataFrame) -> None:
        output_dir = self.output_dir / "class_imbalance"
        output_dir.mkdir(parents=True, exist_ok=True)

        task_columns = {
            "emotion": self.phase10_config["emotion_column"],
            "topic": self.phase10_config["topic_column"],
        }

        threshold = int(
            self.analysis_config["minority_class_threshold"]
        )

        results = {}

        for task, column in task_columns.items():
            if column not in dataframe.columns:
                continue

            labels = dataframe[column].dropna().astype(str)
            counts = labels.value_counts()

            if counts.empty:
                continue

            distribution = counts.rename_axis("label").reset_index(
                name="count"
            )
            distribution["percentage"] = (
                distribution["count"] / counts.sum() * 100
            ).round(2)

            distribution["minority_class"] = (
                distribution["count"] < threshold
            )

            distribution["imbalance_ratio"] = (
                counts.max() / counts.replace(0, pd.NA)
            ).reindex(distribution["label"]).values

            self._write_csv(
                distribution,
                output_dir / f"{task}_imbalance.csv",
            )

            results[task] = {
                "samples": int(len(labels)),
                "classes": int(len(counts)),
                "largest_class": str(counts.idxmax()),
                "largest_class_count": int(counts.max()),
                "smallest_class": str(counts.idxmin()),
                "smallest_class_count": int(counts.min()),
                "imbalance_ratio": round(
                    float(counts.max() / counts.min()),
                    4,
                ),
                "minority_classes": counts[
                    counts < threshold
                ].index.tolist(),
            }

        self.summary["analyses"]["class_imbalance"] = results

    # ---------------------------------------------------------
    # 12.4 - Human annotation review queues
    # ---------------------------------------------------------

    def create_review_queues(self, dataframe: pd.DataFrame) -> None:
        output_dir = self.output_dir / "human_review"
        output_dir.mkdir(parents=True, exist_ok=True)

        id_column = self.phase10_config["id_column"]
        text_column = self.phase10_config["text_column"]

        maximum = int(
            self.analysis_config["max_review_records"]
        )

        queues = []

        # Missing text or labels should be reviewed.
        for task, column in {
            "emotion": self.phase10_config["emotion_column"],
            "topic": self.phase10_config["topic_column"],
        }.items():

            if column not in dataframe.columns:
                continue

            missing_mask = (
                dataframe[text_column].isna()
                | dataframe[text_column].astype(str).str.strip().eq("")
                | dataframe[column].isna()
            )

            selected = dataframe.loc[
                missing_mask,
                [id_column, text_column, column],
            ].copy()

            if not selected.empty:
                selected["task"] = task
                selected["review_reason"] = (
                    "Missing text or annotation"
                )
                selected = selected.rename(
                    columns={column: "existing_label"}
                )
                queues.append(selected)

        # Conflicting labels for identical normalized text.
        normalized = (
            dataframe[text_column]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        for task, column in {
            "emotion": self.phase10_config["emotion_column"],
            "topic": self.phase10_config["topic_column"],
        }.items():

            if column not in dataframe.columns:
                continue

            temporary = pd.DataFrame({
                "normalized_text": normalized,
                "label": dataframe[column].fillna("MISSING").astype(str),
                "index": dataframe.index,
            })

            conflicts = temporary.groupby(
                "normalized_text"
            )["label"].nunique()

            conflict_texts = conflicts[
                (conflicts > 1) & (conflicts.index != "")
            ].index

            selected = dataframe.loc[
                normalized.isin(conflict_texts),
                [id_column, text_column, column],
            ].copy()

            if not selected.empty:
                selected["task"] = task
                selected["review_reason"] = (
                    "Identical text has conflicting annotations"
                )
                selected = selected.rename(
                    columns={column: "existing_label"}
                )
                queues.append(selected)

        # Combine and remove repeated queue entries.
        if queues:
            review = pd.concat(queues, ignore_index=True)

            review = review.drop_duplicates(
                subset=[id_column, "task", "review_reason"]
            ).head(maximum)
        else:
            review = pd.DataFrame(
                columns=[
                    id_column,
                    text_column,
                    "existing_label",
                    "task",
                    "review_reason",
                ]
            )

        self._write_csv(
            review,
            output_dir / "annotation_review_queue.csv",
        )

        self.summary["analyses"]["human_review"] = {
            "review_queue_rows": int(len(review)),
            "review_reasons": (
                review["review_reason"].value_counts().to_dict()
                if not review.empty
                else {}
            ),
        }

    # ---------------------------------------------------------
    # Main pipeline
    # ---------------------------------------------------------

    def run(self) -> dict[str, Any]:
        logger.info("Starting Phase 12 analysis.")

        training_data = self._read_phase10_training_data()

        self.analyze_prediction_errors()
        self.audit_annotations(training_data)
        self.analyze_imbalance(training_data)
        self.create_review_queues(training_data)

        self.summary["input_data"] = {
            "phase10_training_rows": int(len(training_data)),
            "phase10_training_columns": training_data.columns.tolist(),
            "phase11_report_directory": str(
                self._resolve(self.phase11_config["report_dir"])
            ),
        }

        summary_path = self.output_dir / "phase12_summary.json"

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(
                self.summary,
                file,
                indent=4,
                default=str,
            )

        logger.info("Phase 12 analysis completed.")
        logger.info("Summary saved to %s", summary_path)

        return self.summary
