
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class IngestionResponse(BaseModel):
    success: bool
    job_id: str
    filename: str
    total_records: int = 0
    valid_records: int = 0
    rejected_records: int = 0
    duplicate_records: int = 0
    valid_file: str | None = None
    rejected_file: str | None = None
    checksum_sha256: str | None = None


class IngestionJobResponse(BaseModel):
    job_id: str
    filename: str
    source: str
    status: str
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    total_records: int = 0
    valid_records: int = 0
    rejected_records: int = 0
    duplicate_records: int = 0
    error: str | None = None


class BatchIngestionResponse(BaseModel):
    total_files: int
    successful_files: int
    failed_files: int
    results: list[dict[str, Any]] = Field(
        default_factory=list
    )
