
from __future__ import annotations

import re
import unicodedata
from html import unescape


class TextCleaner:
    """Cleans raw customer feedback while preserving useful content."""

    URL_PATTERN = re.compile(
        r"(?:https?://|www\.)\S+",
        flags=re.IGNORECASE,
    )

    EMAIL_PATTERN = re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    HTML_PATTERN = re.compile(r"<[^>]+>")

    CONTROL_PATTERN = re.compile(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]"
    )

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def clean(self, text: str) -> str:
        if not isinstance(text, str):
            return ""

        result = text

        if self.config.get("remove_html", True):
            result = unescape(result)
            result = self.HTML_PATTERN.sub(" ", result)

        if self.config.get("remove_urls", True):
            result = self.URL_PATTERN.sub(" ", result)

        if self.config.get("remove_email", True):
            result = self.EMAIL_PATTERN.sub(" ", result)

        if self.config.get("normalize_unicode", True):
            result = unicodedata.normalize("NFKC", result)

        if self.config.get("remove_control_characters", True):
            result = self.CONTROL_PATTERN.sub(" ", result)

        if self.config.get("remove_extra_whitespace", True):
            result = re.sub(r"\s+", " ", result).strip()

        return result
