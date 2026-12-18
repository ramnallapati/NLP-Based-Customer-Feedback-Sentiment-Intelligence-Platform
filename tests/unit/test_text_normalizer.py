
from src.preprocessing.normalization.text_normalizer import (
    TextNormalizer,
)


def test_lowercase():
    normalizer = TextNormalizer()

    assert normalizer.normalize("GREAT PRODUCT") == "great product"


def test_expand_contractions():
    normalizer = TextNormalizer()

    result = normalizer.normalize(
        "I don't like this product"
    )

    assert result == "i do not like this product"


def test_preserve_numbers():
    normalizer = TextNormalizer()

    result = normalizer.normalize(
        "Product 123 is good"
    )

    assert "123" in result


def test_remove_punctuation():
    normalizer = TextNormalizer()

    result = normalizer.normalize(
        "Excellent!!! Product..."
    )

    assert result == "excellent product"


def test_empty_input():
    normalizer = TextNormalizer()

    assert normalizer.normalize("") == ""
