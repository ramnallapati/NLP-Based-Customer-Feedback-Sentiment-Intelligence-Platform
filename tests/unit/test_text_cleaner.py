
from src.preprocessing.cleaning.text_cleaner import TextCleaner


def test_remove_html():
    cleaner = TextCleaner()

    result = cleaner.clean(
        "<p>Excellent product</p>"
    )

    assert result == "Excellent product"


def test_remove_url():
    cleaner = TextCleaner()

    result = cleaner.clean(
        "Good product https://example.com"
    )

    assert "https://" not in result
    assert "Good product" in result


def test_remove_email():
    cleaner = TextCleaner()

    result = cleaner.clean(
        "Contact test@example.com for help"
    )

    assert "test@example.com" not in result


def test_normalize_unicode():
    cleaner = TextCleaner()

    result = cleaner.clean("café")

    assert result == "café"


def test_empty_input():
    cleaner = TextCleaner()

    assert cleaner.clean(None) == ""
