
import pandas as pd

from src.features.text_features import TextFeatureExtractor


def test_extract_text_features():
    extractor = TextFeatureExtractor()

    result = extractor.extract_one(
        "This Product is GREAT!!!"
    )

    assert result["character_count"] == 24
    assert result["word_count"] == 4
    assert result["exclamation_count"] == 3
    assert result["uppercase_ratio"] > 0


def test_empty_text_features():
    extractor = TextFeatureExtractor()

    result = extractor.extract_one("")

    assert result["character_count"] == 0
    assert result["word_count"] == 0
    assert result["average_word_length"] == 0


def test_transform_dataframe():
    extractor = TextFeatureExtractor()

    dataframe = pd.DataFrame({
        "normalized_text": [
            "excellent product",
            "bad product",
        ]
    })

    result = extractor.transform(dataframe)

    assert "word_count" in result.columns
    assert len(result) == 2
