
import pandas as pd

from src.data.profiling.dataset_profiler import DatasetProfiler


def test_basic_profile(tmp_path):
    dataframe = pd.DataFrame(
        {
            "feedback_id": ["F001", "F002"],
            "review_text": ["Good product", "Bad product"],
            "sentiment": ["positive", "negative"],
        }
    )

    profiler = DatasetProfiler(tmp_path)

    report = profiler.basic_profile(dataframe)

    assert report["dataset_overview"]["total_records"] == 2
    assert report["dataset_overview"]["total_columns"] == 3


def test_text_profile(tmp_path):
    dataframe = pd.DataFrame(
        {
            "review_text": [
                "Good product",
                "Very excellent product",
            ]
        }
    )

    profiler = DatasetProfiler(tmp_path)

    report = profiler.text_profile(dataframe)

    assert report["non_empty_feedback"] == 2
    assert report["character_length"]["mean"] > 0
    assert report["word_count"]["mean"] > 0


def test_profile_creates_report(tmp_path):
    dataframe = pd.DataFrame(
        {
            "review_text": ["Excellent product", "Poor quality"],
            "sentiment": ["positive", "negative"],
            "rating": [5, 1],
        }
    )

    profiler = DatasetProfiler(tmp_path)

    report = profiler.profile(dataframe)

    assert "basic_profile" in report
    assert "text_profile" in report

    assert (tmp_path / "dataset_profile.json").exists()
    assert (tmp_path / "missing_values.csv").exists()
    assert (tmp_path / "sentiment_distribution.csv").exists()
