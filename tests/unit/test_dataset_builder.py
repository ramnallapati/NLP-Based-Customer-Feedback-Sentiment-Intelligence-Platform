
import pandas as pd

from src.nlp.intelligence.dataset_builder import IntelligenceDatasetBuilder


def test_build_template(tmp_path):
    input_file = tmp_path / "feedback.csv"

    pd.DataFrame(
        {
            "normalized_text": [
                "delivery was excellent",
                "the product arrived damaged",
                "",
            ],
            "sentiment": ["positive", "negative", "neutral"],
        }
    ).to_csv(input_file, index=False)

    builder = IntelligenceDatasetBuilder()
    result = builder.build_template(input_file)

    assert len(result) == 2
    assert "emotion_label" in result.columns
    assert "topic_label" in result.columns
    assert result.iloc[0]["emotion_annotation_status"] == "pending"
    assert result.iloc[0]["emotion_label"] == ""


def test_save_template(tmp_path):
    builder = IntelligenceDatasetBuilder()
    dataframe = pd.DataFrame(
        {
            "normalized_text": ["good service"],
            "emotion_label": [""],
            "topic_label": [""],
        }
    )

    output = builder.save_template(
        dataframe,
        tmp_path / "output" / "annotation.csv",
    )

    assert output.exists()
    assert len(pd.read_csv(output)) == 1
