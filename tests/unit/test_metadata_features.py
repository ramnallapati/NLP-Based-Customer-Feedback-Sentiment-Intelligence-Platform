
import pandas as pd

from src.features.metadata_features import MetadataFeatureExtractor


def test_rating_features():
    extractor = MetadataFeatureExtractor()

    dataframe = pd.DataFrame({
        "rating": [5, 2, None],
    })

    result = extractor.transform(dataframe)

    assert result["rating_numeric"].iloc[0] == 5
    assert result["rating_missing"].tolist() == [0, 0, 1]


def test_date_features():
    extractor = MetadataFeatureExtractor()

    dataframe = pd.DataFrame({
        "created_at": [
            "2025-01-01T10:00:00Z",
            None,
        ]
    })

    result = extractor.transform(dataframe)

    assert result["review_year"].iloc[0] == 2025
    assert result["review_date_missing"].tolist() == [0, 1]


def test_original_columns_preserved():
    extractor = MetadataFeatureExtractor()

    dataframe = pd.DataFrame({
        "feedback_id": ["F1"],
        "rating": [4],
    })

    result = extractor.transform(dataframe)

    assert result["feedback_id"].iloc[0] == "F1"
