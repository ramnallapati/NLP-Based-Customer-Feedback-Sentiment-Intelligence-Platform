
import pandas as pd
import pytest

from src.preprocessing.pipelines.preprocessing_pipeline import (
    PreprocessingPipeline,
)


@pytest.fixture
def pipeline():
    return PreprocessingPipeline()


def test_transform_preserves_original_text(pipeline):
    dataframe = pd.DataFrame({
        "feedback_id": ["F1"],
        "review_text": ["I don't like this product!!!"],
    })

    valid, rejected, report = pipeline.transform(dataframe)

    assert len(valid) == 1
    assert len(rejected) == 0

    assert valid.iloc[0]["review_text"] == (
        "I don't like this product!!!"
    )

    assert valid.iloc[0]["normalized_text"] == (
        "i do not like this product"
    )


def test_transform_creates_tokens(pipeline):
    dataframe = pd.DataFrame({
        "review_text": ["This product is excellent"],
    })

    valid, _, _ = pipeline.transform(dataframe)

    assert isinstance(valid.iloc[0]["tokens"], list)
    assert "excellent" in valid.iloc[0]["tokens"]


def test_empty_text_is_rejected(pipeline):
    dataframe = pd.DataFrame({
        "review_text": ["<p></p>"],
    })

    valid, rejected, _ = pipeline.transform(dataframe)

    assert len(valid) == 0
    assert len(rejected) == 1


def test_missing_text_column_raises_error(pipeline):
    dataframe = pd.DataFrame({
        "rating": [5],
    })

    with pytest.raises(ValueError):
        pipeline.transform(dataframe)


def test_empty_dataframe_raises_error(pipeline):
    dataframe = pd.DataFrame({
        "review_text": [],
    })

    with pytest.raises(ValueError):
        pipeline.transform(dataframe)


def test_report_counts_records(pipeline):
    dataframe = pd.DataFrame({
        "review_text": [
            "Excellent product",
            "",
            "Not good",
        ],
    })

    valid, rejected, report = pipeline.transform(dataframe)

    assert report["total_records"] == 3
    assert report["valid_records"] == 2
    assert report["rejected_records"] == 1
    assert len(valid) == 2
    assert len(rejected) == 1
