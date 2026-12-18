
import pandas as pd

from src.data.validation.dataset_validator import DatasetValidator


def test_valid_records_are_accepted():
    dataframe = pd.DataFrame(
        {
            "feedback_id": ["F001", "F002"],
            "review_text": [
                "Excellent product",
                "Good customer service",
            ],
            "rating": [5, 4],
            "sentiment": ["positive", "positive"],
        }
    )

    validator = DatasetValidator()

    valid, invalid, report = validator.validate(dataframe)

    assert len(valid) == 2
    assert len(invalid) == 0
    assert report.valid_records == 2


def test_missing_text_is_rejected():
    dataframe = pd.DataFrame(
        {
            "feedback_id": ["F001", "F002"],
            "review_text": ["Good product", None],
            "rating": [5, 3],
        }
    )

    validator = DatasetValidator()

    valid, invalid, report = validator.validate(dataframe)

    assert len(valid) == 1
    assert len(invalid) == 1
    assert report.missing_text == 1


def test_duplicate_ids_are_rejected():
    dataframe = pd.DataFrame(
        {
            "feedback_id": ["F001", "F001"],
            "review_text": [
                "Excellent product",
                "Good product",
            ],
            "rating": [5, 4],
        }
    )

    validator = DatasetValidator()

    valid, invalid, report = validator.validate(dataframe)

    assert len(valid) == 1
    assert len(invalid) == 1
    assert report.duplicate_ids == 1


def test_invalid_rating_is_rejected():
    dataframe = pd.DataFrame(
        {
            "feedback_id": ["F001", "F002"],
            "review_text": ["Good product", "Bad product"],
            "rating": [5, 8],
        }
    )

    validator = DatasetValidator()

    valid, invalid, report = validator.validate(dataframe)

    assert len(valid) == 1
    assert len(invalid) == 1
    assert report.invalid_ratings == 1


def test_missing_sentiment_is_not_rejected():
    dataframe = pd.DataFrame(
        {
            "feedback_id": ["F001"],
            "review_text": ["Product works well"],
            "rating": [4],
            "sentiment": [None],
        }
    )

    validator = DatasetValidator()

    valid, invalid, report = validator.validate(dataframe)

    assert len(valid) == 1
    assert len(invalid) == 0
    assert report.missing_sentiment == 1
