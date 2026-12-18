
from src.preprocessing.linguistic.linguistic_processor import (
    LinguisticProcessor,
)


def test_remove_stopwords():
    processor = LinguisticProcessor()

    result = processor.remove_stopwords(
        ["this", "product", "is", "excellent"]
    )

    assert result == ["product", "excellent"]


def test_preserve_negation():
    processor = LinguisticProcessor()

    result = processor.remove_stopwords(
        ["this", "product", "is", "not", "good"]
    )

    assert "not" in result
    assert "good" in result


def test_disable_stopword_removal():
    processor = LinguisticProcessor(
        {"remove_stopwords": False}
    )

    tokens = ["this", "is", "good"]

    assert processor.remove_stopwords(tokens) == tokens


def test_empty_tokens():
    processor = LinguisticProcessor()

    result = processor.process([])

    assert result["tokens"] == []
    assert result["filtered_tokens"] == []
