
import pytest

from src.nlp.intelligence.label_schema import (
    EMOTION_LABELS,
    TOPIC_LABELS,
    normalize_label,
    validate_labels,
)


def test_normalize_label():
    assert normalize_label("Customer Support") == "customer_support"
    assert normalize_label("Product-Quality") == "product_quality"


def test_valid_emotion_labels():
    validate_labels(["joy", "anger"], EMOTION_LABELS, "emotion")


def test_invalid_emotion_label():
    with pytest.raises(ValueError):
        validate_labels(["happy"], EMOTION_LABELS, "emotion")


def test_valid_topic_labels():
    validate_labels(
        ["delivery", "customer_support"],
        TOPIC_LABELS,
        "topic",
    )
