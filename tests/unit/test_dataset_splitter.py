
import pandas as pd
import pytest

from src.features.data_splitter import DatasetSplitter


def test_three_way_split():
    config = {
        "train_size": 0.70,
        "validation_size": 0.15,
        "test_size": 0.15,
        "stratify": True,
        "random_state": 42,
    }

    dataframe = pd.DataFrame({
        "review_text": [f"review {i}" for i in range(100)],
        "sentiment": (
            ["positive"] * 40
            + ["negative"] * 40
            + ["neutral"] * 20
        ),
    })

    splitter = DatasetSplitter(config)
    result = splitter.split(dataframe)

    assert set(result) == {"train", "validation", "test"}

    assert (
        len(result["train"])
        + len(result["validation"])
        + len(result["test"])
        == 100
    )


def test_split_sizes_must_sum_to_one():
    splitter = DatasetSplitter({
        "train_size": 0.60,
        "validation_size": 0.20,
        "test_size": 0.10,
    })

    dataframe = pd.DataFrame({
        "sentiment": ["positive", "negative", "neutral"],
    })

    with pytest.raises(ValueError):
        splitter.split(dataframe)


def test_unlabelled_records_are_removed():
    splitter = DatasetSplitter({
        "train_size": 0.70,
        "validation_size": 0.15,
        "test_size": 0.15,
        "stratify": False,
        "random_state": 42,
    })

    dataframe = pd.DataFrame({
        "sentiment": (
            ["positive"] * 10
            + ["negative"] * 10
            + [None]
        ),
    })

    result = splitter.split(dataframe)

    total = sum(len(frame) for frame in result.values())

    assert total == 20
