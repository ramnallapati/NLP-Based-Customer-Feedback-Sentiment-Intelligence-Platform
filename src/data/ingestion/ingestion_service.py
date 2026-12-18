
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from dataclasses import asdict, is_dataclass

from src.data.collection.dataset_loader import DatasetLoader
from src.data.validation.dataset_validator import DatasetValidator
from src.data.ingestion.ingestion_job_store import (
    IngestionJobStore,
)


logger = logging.getLogger(__name__)


class IngestionService:
    """Orchestrates dataset loading, validation and persistence."""

    def __init__(
        self,
        config_path: str = "configs/ingestion_config.yaml",
        loader: DatasetLoader | None = None,
        validator: DatasetValidator | None = None,
        job_store: IngestionJobStore | None = None,
    ) -> None:
        self.project_root = Path(__file__).resolve().parents[3]

        self.config_path = (
            self.project_root / config_path
        )

        with self.config_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            self.config = yaml.safe_load(file)

        self.settings = self.config["ingestion"]

        self.loader = loader or DatasetLoader()
        self.validator = validator or DatasetValidator()

        self.job_store = job_store or IngestionJobStore(
            str(
                self.project_root
                / self.settings["directories"]["reports"]
                / "jobs.json"
            )
        )

        self._create_directories()

    def _create_directories(self) -> None:
        for directory in self.settings["directories"].values():
            path = self.project_root / directory
            path.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, file_path: str | Path) -> Path:
        path = Path(file_path)

        if not path.is_absolute():
            path = self.project_root / path

        path = path.resolve()

        # Reject paths outside the project root.
        try:
            path.relative_to(self.project_root.resolve())
        except ValueError as exc:
            raise ValueError(
                "Input file must be inside the project directory."
            ) from exc

        return path

    def _check_file(self, file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError("Input path must be a file.")

        extension = file_path.suffix.lower()

        allowed = self.settings["supported_extensions"]

        if extension not in allowed:
            raise ValueError(
                f"Unsupported file extension: {extension}"
            )

        maximum_size = (
            self.settings["max_file_size_mb"] * 1024 * 1024
        )

        if file_path.stat().st_size > maximum_size:
            raise ValueError(
                "File exceeds configured maximum size."
            )

    @staticmethod
    def _checksum(file_path: Path) -> str:
        digest = hashlib.sha256()

        with file_path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def _remove_duplicate_ids(
        self,
        dataframe: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Keep the first occurrence of each feedback_id.
        Return duplicate rows separately.
        """
        if not self.settings["duplicate_detection"]["enabled"]:
            return dataframe.copy(), dataframe.iloc[0:0].copy()

        if self.settings["duplicate_detection"]["strategy"] != "feedback_id":
            raise ValueError(
                "Unsupported duplicate detection strategy."
            )

        duplicate_mask = dataframe.duplicated(
            subset=["feedback_id"],
            keep="first",
        )

        duplicates = dataframe.loc[duplicate_mask].copy()
        unique_records = dataframe.loc[~duplicate_mask].copy()

        return unique_records, duplicates

    def _save_dataframe(
        self,
        dataframe: pd.DataFrame,
        directory: str,
        filename: str,
    ) -> str:
        output_path = (
            self.project_root
            / directory
            / filename
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_format = self.settings["output"]["file_format"]

        if output_format != "csv":
            raise ValueError(
                f"Unsupported output format: {output_format}"
            )

        dataframe.to_csv(
            output_path,
            index=False,
            encoding="utf-8",
        )

        return str(output_path.relative_to(self.project_root))

    def ingest_file(
        self,
        file_path: str | Path,
        source: str = "batch",
    ) -> dict[str, Any]:
        path = self._resolve_path(file_path)

        job = self.job_store.create_job(
            filename=path.name,
            source=source,
        )

        job_id = job["job_id"]

        try:
            self.job_store.update_job(
                job_id,
                {
                    "status": "processing",
                    "started_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                },
            )

            self._check_file(path)

            checksum = self._checksum(path)

            dataframe = self.loader.load(path)

            total_records = len(dataframe)

            unique_data, duplicate_data = (
                self._remove_duplicate_ids(dataframe)
            )

            # Phase 3 validator returns:
            # (valid_data, invalid_data, validation_report)

            valid_data, rejected_data, validation_report = (
                self.validator.validate(unique_data)
            )

            valid_data = valid_data.copy()
            rejected_data = rejected_data.copy()

            # Duplicate IDs are rejected separately from
            # ordinary validation failures.
            if not duplicate_data.empty:
                duplicate_data = duplicate_data.copy()
                duplicate_data["validation_errors"] = (
                    "Duplicate feedback_id"
                )

                rejected_data = pd.concat(
                    [rejected_data, duplicate_data],
                    ignore_index=True,
                )

            timestamp = datetime.now(
                timezone.utc
            ).strftime("%Y%m%d_%H%M%S")

            valid_path = None
            rejected_path = None

            if self.settings["output"]["save_valid_records"]:
                valid_path = self._save_dataframe(
                    valid_data,
                    self.settings["directories"]["interim"],
                    f"valid_feedback_{job_id}.csv",
                )

            if self.settings["output"]["save_rejected_records"]:
                rejected_path = self._save_dataframe(
                    rejected_data,
                    self.settings["directories"]["rejected"],
                    f"rejected_feedback_{job_id}.csv",
                )

            report = {
                "job_id": job_id,
                "filename": path.name,
                "source": source,
                "checksum_sha256": checksum,
                "created_at": job["created_at"],
                "completed_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "total_records": total_records,
                "valid_records": len(valid_data),
                "rejected_records": len(rejected_data),
                "duplicate_records": len(duplicate_data),
                "valid_file": valid_path,
                "rejected_file": rejected_path,
                "validation_report": (
                    validation_report.to_dict()
                    if hasattr(validation_report, "to_dict")
                    else validation_report
                    if isinstance(validation_report, dict)
                    else vars(validation_report)
                ),
            }

            report_path = (
                self.project_root
                / self.settings["directories"]["reports"]
                / f"ingestion_{job_id}.json"
            )

            report_path.write_text(
                json.dumps(
                    report,
                    indent=4,
                    default=str,
                ),
                encoding="utf-8",
            )

            self.job_store.update_job(
                job_id,
                {
                    "status": "completed",
                    "completed_at": report["completed_at"],
                    "total_records": total_records,
                    "valid_records": len(valid_data),
                    "rejected_records": len(rejected_data),
                    "duplicate_records": len(duplicate_data),
                    "checksum_sha256": checksum,
                    "valid_file": valid_path,
                    "rejected_file": rejected_path,
                    "report_file": str(
                        report_path.relative_to(self.project_root)
                    ),
                },
            )

            logger.info(
                "Ingestion completed: job_id=%s valid=%s rejected=%s",
                job_id,
                len(valid_data),
                len(rejected_data),
            )

            return {
                "success": True,
                **report,
            }

        except Exception as exc:
            logger.exception(
                "Ingestion failed: job_id=%s",
                job_id,
            )

            self.job_store.update_job(
                job_id,
                {
                    "status": "failed",
                    "completed_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "error": str(exc),
                },
            )

            raise
