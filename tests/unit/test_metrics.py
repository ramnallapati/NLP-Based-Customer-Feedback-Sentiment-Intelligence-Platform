
import pytest

from src.evaluation.metrics import ClassificationMetrics


def test_classification_metrics():
    result = ClassificationMetrics.calculate(
        ["positive", "negative", "neutral", "positive"],
        ["positive", "negative", "positive", "positive"],
    )

    assert result["sample_count"] == 4
    assert 0 <= result["accuracy"] <= 1
    assert 0 <= result["macro_f1"] <= 1
    assert result["labels"] == ["negative", "neutral", "positive"]
    assert len(result["confusion_matrix"]) == 3


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        ClassificationMetrics.calculate(
            ["positive"],
            ["negative", "positive"],
        )


def test_expected_calibration_error():
    result = ClassificationMetrics.expected_calibration_error(
        y_true=["positive", "negative"],
        y_pred=["positive", "positive"],
        confidence=[0.9, 0.8],
        bins=10,
    )

    assert 0 <= result <= 1


def test_confidence_out_of_range():
    with pytest.raises(ValueError):
        ClassificationMetrics.expected_calibration_error(
            ["positive"],
            ["positive"],
            [1.5],
        )
