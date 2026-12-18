
import pandas as pd

from src.data.ingestion.ingestion_service import (
    IngestionService,
)
from src.data.ingestion.ingestion_job_store import (
    IngestionJobStore,
)
from src.data.ingestion.batch_ingestion import BatchIngestion


def test_batch_ingestion_processes_supported_files(tmp_path):
    raw_directory = tmp_path / "raw"
    raw_directory.mkdir()

    pd.DataFrame({
        "review_text": [
            "Excellent product",
            "Very useful product",
        ],
        "rating": [5, 4],
        "sentiment": ["positive", "positive"],
    }).to_csv(
        raw_directory / "reviews.csv",
        index=False,
    )

    service = IngestionService()

    service.project_root = tmp_path

    service.settings["directories"] = {
        "raw": "raw",
        "interim": "interim",
        "processed": "processed",
        "rejected": "rejected",
        "reports": "reports",
    }

    service.settings["output"]["save_valid_records"] = True
    service.settings["output"]["save_rejected_records"] = True

    service.job_store = IngestionJobStore(
        str(tmp_path / "reports" / "jobs.json")
    )

    batch = BatchIngestion(service)

    result = batch.run(raw_directory)

    assert result["total_files"] == 1
    assert result["successful_files"] == 1
    assert result["failed_files"] == 0
