
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.data.ingestion.ingestion_service import IngestionService


logger = logging.getLogger(__name__)


class BatchIngestion:
    """Processes multiple supported files independently."""

    def __init__(
        self,
        ingestion_service: IngestionService | None = None,
    ) -> None:
        self.service = ingestion_service or IngestionService()

    def run(
        self,
        input_directory: str | Path,
    ) -> dict[str, Any]:
        directory = Path(input_directory)

        if not directory.is_absolute():
            directory = self.service.project_root / directory

        if not directory.exists() or not directory.is_dir():
            raise FileNotFoundError(
                f"Input directory not found: {directory}"
            )

        extensions = self.service.settings[
            "supported_extensions"
        ]

        files = sorted(
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in extensions
        )

        results = []

        for file_path in files:
            try:
                result = self.service.ingest_file(
                    file_path,
                    source="batch",
                )

                results.append({
                    "filename": file_path.name,
                    "status": "completed",
                    "job_id": result["job_id"],
                    "valid_records": result["valid_records"],
                    "rejected_records": result["rejected_records"],
                })

            except Exception as exc:
                logger.exception(
                    "Batch ingestion failed for %s",
                    file_path.name,
                )

                results.append({
                    "filename": file_path.name,
                    "status": "failed",
                    "error": str(exc),
                })

        return {
            "total_files": len(files),
            "successful_files": sum(
                item["status"] == "completed"
                for item in results
            ),
            "failed_files": sum(
                item["status"] == "failed"
                for item in results
            ),
            "results": results,
        }
