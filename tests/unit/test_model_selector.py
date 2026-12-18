
import pytest

from src.evaluation.model_selector import ModelSelector


def test_select_highest_macro_f1():
    results = [
        {
            "model_name": "traditional_ml",
            "metrics": {"macro_f1": 0.78},
        },
        {
            "model_name": "transformer",
            "metrics": {"macro_f1": 0.91},
        },
    ]

    selector = ModelSelector(metric="macro_f1")
    result = selector.select(results)

    assert result["selected_model"] == "transformer"
    assert result["selection_score"] == 0.91


def test_selector_rejects_unsupported_metric():
    with pytest.raises(ValueError):
        ModelSelector(metric="roc_auc")


def test_selector_rejects_empty_results():
    selector = ModelSelector()

    with pytest.raises(ValueError):
        selector.select([])
