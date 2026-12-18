
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


class IngestionJobStore:
    """Thread-safe JSON-based ingestion job metadata store."""

    def __init__(
        self,
        storage_path: str = "artifacts/ingestion/jobs.json",
    ) -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        self._lock = threading.RLock()

        if not self.storage_path.exists():
            self._write({})

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _read(self) -> dict[str, Any]:
        if not self.storage_path.exists():
            return {}

        with self.storage_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    def _write(self, jobs: dict[str, Any]) -> None:
        temporary_path = self.storage_path.with_suffix(".tmp")

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                jobs,
                file,
                indent=4,
                ensure_ascii=False,
            )

        temporary_path.replace(self.storage_path)

    def create_job(
        self,
        filename: str,
        source: str = "file_upload",
    ) -> dict[str, Any]:
        job_id = str(uuid4())

        job = {
            "job_id": job_id,
            "filename": filename,
            "source": source,
            "status": "pending",
            "created_at": self._now(),
            "started_at": None,
            "completed_at": None,
            "total_records": 0,
            "valid_records": 0,
            "rejected_records": 0,
            "duplicate_records": 0,
            "error": None,
        }

        with self._lock:
            jobs = self._read()
            jobs[job_id] = job
            self._write(jobs)

        return job

    def update_job(
        self,
        job_id: str,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            jobs = self._read()

            if job_id not in jobs:
                raise KeyError(
                    f"Ingestion job not found: {job_id}"
                )

            jobs[job_id].update(updates)
            self._write(jobs)

            return jobs[job_id]

    def get_job(
        self,
        job_id: str,
    ) -> dict[str, Any] | None:
        with self._lock:
            return self._read().get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = self._read()

            return sorted(
                jobs.values(),
                key=lambda item: item["created_at"],
                reverse=True,
            )
