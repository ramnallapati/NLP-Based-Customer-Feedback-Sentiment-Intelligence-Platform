
from __future__ import annotations

import re
import unicodedata


class TextNormalizer:
    """Normalizes cleaned text for downstream NLP tasks."""

    CONTRACTIONS = {
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "can't": "cannot",
        "couldn't": "could not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "won't": "will not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not",
        "mustn't": "must not",
        "i'm": "i am",
        "you're": "you are",
        "we're": "we are",
        "they're": "they are",
        "it's": "it is",
        "that's": "that is",
        "what's": "what is",
        "i've": "i have",
        "we've": "we have",
        "they've": "they have",
        "i'll": "i will",
        "you'll": "you will",
        "we'll": "we will",
        "they'll": "they will",
    }

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def expand_contractions(self, text: str) -> str:
        for contraction, expanded in self.CONTRACTIONS.items():
            pattern = re.compile(
                rf"\b{re.escape(contraction)}\b",
                flags=re.IGNORECASE,
            )
            text = pattern.sub(expanded, text)

        return text

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return ""

        result = text

        if self.config.get("expand_contractions", True):
            result = self.expand_contractions(result)

        if self.config.get("lowercase", True):
            result = result.lower()

        if self.config.get("remove_punctuation", True):
          result = "".join(
              " " if unicodedata.category(char).startswith("P") else char
              for char in result
          )

        if self.config.get("remove_numbers", False):
            result = re.sub(r"\d+", " ", result)

        result = re.sub(r"\s+", " ", result).strip()

        return result
