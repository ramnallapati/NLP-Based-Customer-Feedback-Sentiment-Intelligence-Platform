
import pandas as pd
import pytest

from src.analysis.dataset_analyzer import DatasetAnalyzer
from src.analysis.sentiment_analyzer import SentimentAnalyzer


def test_dataset_analyzer():
    dataframe = pd.DataFrame({
        "normalized_text": ["good product", "bad product"],
        "rating": [5, 1],
    })

    result = DatasetAnalyzer().analyze(dataframe)

    assert result["row_count"] == 2
    assert result["column_count"] == 2
    assert "text_statistics" in result
    assert "rating_statistics" in result


def test_sentiment_distribution():
    dataframe = pd.DataFrame({
        "sentiment": [
            "positive",
            "positive",
            "negative",
            "neutral",
        ]
    })

    result = SentimentAnalyzer().analyze(dataframe)

    assert result["total_labelled_records"] == 4
    assert result["class_distribution"]["positive"] == 2
    assert result["majority_class"] == "positive"


def test_empty_dataset_raises_error():
    dataframe = pd.DataFrame()

    with pytest.raises(ValueError):
        DatasetAnalyzer().analyze(dataframe)


def test_unlabelled_sentiment():
    dataframe = pd.DataFrame({
        "sentiment": [None, None],
    })

    result = SentimentAnalyzer().analyze(dataframe)

    assert result["total_labelled_records"] == 0
    assert result["imbalance_ratio"] is None
