
import pandas as pd

from src.optimization.error_analyzer import SentimentErrorAnalyzer

def test_error_analyzer_creates_reports(tmp_path):
    dataframe = pd.DataFrame({
        "normalized_text": [
            "excellent product",
            "very bad product",
            "average product",
        ]
    })

    y_true = ["positive", "negative", "neutral"]
    y_pred = ["positive", "positive", "neutral"]

    result = SentimentErrorAnalyzer.analyze(
        dataframe=dataframe,
        y_true=y_true,
        y_pred=y_pred,
        text_column="normalized_text",
        output_dir=tmp_path,
    )

    assert result["total_reviews"] == 3
    assert result["correct_predictions"] == 2
    assert result["incorrect_predictions"] == 1
    assert (tmp_path / "misclassified_reviews.csv").exists()
    assert (tmp_path / "confusion_matrix.csv").exists()