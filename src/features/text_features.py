
from __future__ import annotations

import re

import pandas as pd


class TextFeatureExtractor:
    """Extracts statistical features from customer review text."""

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    @staticmethod
    def _safe_text(value) -> str:
        if pd.isna(value):
            return ""
        return str(value)

    @staticmethod
    def _count_sentences(text: str) -> int:
        if not text.strip():
            return 0

        sentences = re.split(r"[.!?]+", text)
        return sum(bool(sentence.strip()) for sentence in sentences)

    def extract_one(self, value) -> dict:
        text = self._safe_text(value)

        words = re.findall(r"\b\w+\b", text)
        characters = len(text)
        word_count = len(words)

        return {
            "character_count": characters,
            "word_count": word_count,
            "sentence_count": self._count_sentences(text),
            "average_word_length": (
                sum(len(word) for word in words) / word_count
                if word_count else 0.0
            ),
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "uppercase_ratio": (
                sum(char.isupper() for char in text)
                / sum(char.isalpha() for char in text)
                if any(char.isalpha() for char in text)
                else 0.0
            ),
            "digit_count": sum(char.isdigit() for char in text),
        }

    def transform(
        self,
        dataframe: pd.DataFrame,
        text_column: str = "normalized_text",
    ) -> pd.DataFrame:
        if text_column not in dataframe.columns:
            raise ValueError(
                f"Missing text column: {text_column}"
            )

        result = dataframe.copy()

        features = result[text_column].apply(
            self.extract_one
        )

        feature_dataframe = pd.DataFrame(
            features.tolist(),
            index=result.index,
        )

        return pd.concat(
            [result, feature_dataframe],
            axis=1,
        )
