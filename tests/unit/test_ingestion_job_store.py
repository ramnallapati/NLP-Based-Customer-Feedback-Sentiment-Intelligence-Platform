
import json

from src.data.ingestion.ingestion_job_store import (
    IngestionJobStore,
)


def test_create_job(tmp_path):
    store = IngestionJobStore(
        str(tmp_path / "jobs.json")
    )

    job = store.create_job("reviews.csv")

    assert job["filename"] == "reviews.csv"
    assert job["status"] == "pending"
    assert job["job_id"]


def test_update_job(tmp_path):
    store = IngestionJobStore(
        str(tmp_path / "jobs.json")
    )

    job = store.create_job("reviews.csv")

    updated = store.update_job(
        job["job_id"],
        {
            "status": "completed",
            "valid_records": 100,
        },
    )

    assert updated["status"] == "completed"
    assert updated["valid_records"] == 100


def test_get_job(tmp_path):
    store = IngestionJobStore(
        str(tmp_path / "jobs.json")
    )

    job = store.create_job("reviews.csv")

    result = store.get_job(job["job_id"])

    assert result is not None
    assert result["filename"] == "reviews.csv"


def test_list_jobs(tmp_path):
    store = IngestionJobStore(
        str(tmp_path / "jobs.json")
    )

    store.create_job("first.csv")
    store.create_job("second.csv")

    jobs = store.list_jobs()

    assert len(jobs) == 2


def test_unknown_job_update_raises_error(tmp_path):
    store = IngestionJobStore(
        str(tmp_path / "jobs.json")
    )

    try:
        store.update_job(
            "unknown-id",
            {"status": "completed"},
        )
        assert False, "Expected KeyError"
    except KeyError:
        pass
