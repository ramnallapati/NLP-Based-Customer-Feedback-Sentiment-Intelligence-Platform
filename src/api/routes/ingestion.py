
from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from src.data.ingestion.ingestion_service import IngestionService
from src.data.ingestion.batch_ingestion import BatchIngestion
from src.schemas.ingestion import (
    BatchIngestionResponse,
    IngestionResponse,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/ingestion",
    tags=["Data Ingestion"],
)

service = IngestionService()
batch_service = BatchIngestion(service)


@router.post(
    "/upload",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    file: UploadFile = File(...),
):
    """Upload a dataset and start synchronous ingestion."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    extension = Path(file.filename).suffix.lower()

    allowed = service.settings["supported_extensions"]

    if extension not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file extension: {extension}",
        )

    maximum_size = (
        service.settings["max_file_size_mb"] * 1024 * 1024
    )

    raw_directory = (
        service.project_root
        / service.settings["directories"]["raw"]
    )

    raw_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Never use the supplied filename as a filesystem path.
    safe_filename = f"{uuid4().hex}{extension}"
    destination = raw_directory / safe_filename

    size = 0

    try:
        with destination.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)

                if size > maximum_size:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded file exceeds the maximum size.",
                    )

                output.write(chunk)

        result = service.ingest_file(
            destination,
            source="api_upload",
        )

        return IngestionResponse(
            success=result["success"],
            job_id=result["job_id"],
            filename=file.filename,
            total_records=result["total_records"],
            valid_records=result["valid_records"],
            rejected_records=result["rejected_records"],
            duplicate_records=result["duplicate_records"],
            valid_file=result["valid_file"],
            rejected_file=result["rejected_file"],
            checksum_sha256=result["checksum_sha256"],
        )

    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    except Exception as exc:
        destination.unlink(missing_ok=True)

        logger.exception("Dataset upload failed")

        raise HTTPException(
            status_code=422,
            detail=f"Dataset ingestion failed: {exc}",
        ) from exc

    finally:
        await file.close()


@router.post(
    "/batch",
    response_model=BatchIngestionResponse,
)
def ingest_batch():
    """Ingest all supported files from the raw directory."""

    try:
        raw_directory = (
            service.project_root
            / service.settings["directories"]["raw"]
        )

        result = batch_service.run(raw_directory)

        return BatchIngestionResponse(**result)

    except Exception as exc:
        logger.exception("Batch ingestion failed")

        raise HTTPException(
            status_code=500,
            detail="Batch ingestion could not be completed.",
        ) from exc


@router.get("/jobs")
def list_ingestion_jobs():
    return {
        "jobs": service.job_store.list_jobs()
    }


@router.get("/jobs/{job_id}")
def get_ingestion_job(job_id: str):
    job = service.job_store.get_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Ingestion job not found.",
        )

    return job
