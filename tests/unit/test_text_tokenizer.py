
from src.preprocessing.tokenization.text_tokenizer import (
    TextTokenizer,
)


def test_tokenize_sentence():
    tokenizer = TextTokenizer()

    result = tokenizer.tokenize(
        "this product is excellent"
    )

    assert result == [
        "this",
        "product",
        "is",
        "excellent",
    ]


def test_tokenize_empty_text():
    tokenizer = TextTokenizer()

    assert tokenizer.tokenize("") == []


def test_minimum_token_length():
    tokenizer = TextTokenizer(
        {"min_token_length": 3}
    )

    result = tokenizer.tokenize(
        "I am very happy"
    )

    assert result == ["very", "happy"]
