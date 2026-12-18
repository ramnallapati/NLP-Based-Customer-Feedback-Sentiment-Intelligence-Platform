
from __future__ import annotations

import re


class TextTokenizer:
    """Tokenizes normalized customer feedback."""

    TOKEN_PATTERN = re.compile(
        r"[^\W_]+(?:['’][^\W_]+)*",
        flags=re.UNICODE,
    )

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def tokenize(self, text: str) -> list[str]:
        if not isinstance(text, str) or not text.strip():
            return []

        tokens = self.TOKEN_PATTERN.findall(text)

        minimum_length = self.config.get(
            "min_token_length",
            1,
        )

        return [
            token
            for token in tokens
            if len(token) >= minimum_length
        ]
