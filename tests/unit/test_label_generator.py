
import pandas as pd

import pytest

from src.features.label_generator import SentimentLabelGenerator


@pytest.fixture
def label_config():
    return {
        "strategy": "existing_or_rating",
        "rating_mapping": {
            "negative": [1, 2],
            "neutral": [3],
            "positive": [4, 5],
        },
        "existing_label_priority": True,
        "allowed_labels": [
            "negative",
            "neutral",
            "positive",
        ],
    }


def test_rating_based_labels(label_config):
    generator = SentimentLabelGenerator(label_config)

    dataframe = pd.DataFrame({
        "rating": [1, 3, 5],
    })

    result = generator.transform(dataframe)

    assert result["sentiment"].tolist() == [
        "negative",
        "neutral",
        "positive",
    ]

    assert set(result["label_source"]) == {"rating_derived"}


def test_existing_label_has_priority(label_config):
    generator = SentimentLabelGenerator(label_config)

    dataframe = pd.DataFrame({
        "sentiment": ["positive", "negative"],
        "rating": [1, 5],
    })

    result = generator.transform(dataframe)

    assert result["sentiment"].tolist() == [
        "positive",
        "negative",
    ]


def test_missing_rating_stays_unlabelled(label_config):
    generator = SentimentLabelGenerator(label_config)

    dataframe = pd.DataFrame({
        "rating": [None],
    })

    result = generator.transform(dataframe)

    assert pd.isna(result["sentiment"].iloc[0])
    assert result["label_source"].iloc[0] == "unlabelled"


def test_invalid_existing_label_uses_rating(label_config):
    generator = SentimentLabelGenerator(label_config)

    dataframe = pd.DataFrame({
        "sentiment": ["mixed"],
        "rating": [5],
    })

    result = generator.transform(dataframe)

    assert result["sentiment"].iloc[0] == "positive"
    assert result["label_source"].iloc[0] == "rating_derived"



