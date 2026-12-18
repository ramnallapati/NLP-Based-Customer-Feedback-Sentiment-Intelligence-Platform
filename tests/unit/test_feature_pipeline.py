
import yaml
import pandas as pd
import pytest

from src.features.feature_pipeline import FeatureEngineeringPipeline


@pytest.fixture
def pipeline_config(tmp_path):
    config = {
        "phase6": {
            "random_state": 42,
        },
        "input": {
            "text_column": "normalized_text",
            "original_text_column": "review_text",
            "rating_column": "rating",
            "sentiment_column": "sentiment",
            "date_column": "created_at",
            "customer_id_column": "customer_id",
            "product_id_column": "product_id",
        },
        "labels": {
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
        },
        "text_features": {},
        "metadata_features": {},
        "tfidf": {
            "max_features": 100,
            "min_df": 1,
            "max_df": 1.0,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
        },
        "split": {
            "train_size": 0.70,
            "validation_size": 0.15,
            "test_size": 0.15,
            "stratify": True,
        },
        "output": {
            "processed_directory": "processed",
            "artifact_directory": "features",
            "report_directory": "reports",
            "save_tfidf": True,
            "save_feature_names": True,
            "save_eda_report": True,
            "save_visualizations": False,
        },
    }

    config_path = tmp_path / "feature_config.yaml"

    config_path.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    return config_path


def test_feature_pipeline_runs(tmp_path, pipeline_config):
    pipeline = FeatureEngineeringPipeline(
        config_path=str(pipeline_config)
    )

    pipeline.project_root = tmp_path

    dataframe = pd.DataFrame({
        "normalized_text": (
            ["excellent product quality"] * 20
            + ["terrible product quality"] * 20
            + ["average product quality"] * 20
        ),
        "review_text": (
            ["Excellent product"] * 20
            + ["Terrible product"] * 20
            + ["Average product"] * 20
        ),
        "rating": (
            [5] * 20
            + [1] * 20
            + [3] * 20
        ),
    })

    input_path = tmp_path / "input.csv"

    dataframe.to_csv(
        input_path,
        index=False,
    )

    result = pipeline.run(input_path)

    assert result["success"] is True
    assert result["total_labelled_records"] == 60
    assert result["train_records"] > 0
    assert result["validation_records"] > 0
    assert result["test_records"] > 0
    assert result["tfidf_feature_count"] > 0


def test_missing_text_column_fails(tmp_path, pipeline_config):
    pipeline = FeatureEngineeringPipeline(
        config_path=str(pipeline_config)
    )

    input_path = tmp_path / "input.csv"

    pd.DataFrame({
        "rating": [5, 1],
    }).to_csv(input_path, index=False)

    with pytest.raises(ValueError):
        pipeline.run(input_path)


def test_missing_input_file_fails(tmp_path, pipeline_config):
    pipeline = FeatureEngineeringPipeline(
        config_path=str(pipeline_config)
    )

    with pytest.raises(FileNotFoundError):
        pipeline.run(tmp_path / "missing.csv")
