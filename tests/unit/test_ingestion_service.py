
import pandas as pd
import pytest

from src.data.ingestion.ingestion_service import (
    IngestionService,
)


def test_file_checksum(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text(
        "review_text\nGood product\n",
        encoding="utf-8",
    )

    checksum = IngestionService._checksum(file_path)

    assert isinstance(checksum, str)
    assert len(checksum) == 64


def test_reject_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.exe"
    file_path.write_text("invalid", encoding="utf-8")

    service = IngestionService()

    with pytest.raises(ValueError):
        service._check_file(file_path)


def test_reject_missing_file(tmp_path):
    service = IngestionService()

    with pytest.raises(FileNotFoundError):
        service._check_file(tmp_path / "missing.csv")


def test_duplicate_id_detection(tmp_path):
    service = IngestionService()

    dataframe = pd.DataFrame({
        "feedback_id": ["A1", "A1", "A2"],
        "review_text": [
            "Good product",
            "Duplicate record",
            "Bad product",
        ],
    })

    unique_data, duplicate_data = (
        service._remove_duplicate_ids(dataframe)
    )

    assert len(unique_data) == 2
    assert len(duplicate_data) == 1
    assert duplicate_data.iloc[0]["feedback_id"] == "A1"
