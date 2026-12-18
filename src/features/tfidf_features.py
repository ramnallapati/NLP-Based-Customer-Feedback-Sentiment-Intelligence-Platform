
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfFeatureExtractor:
    """Creates sparse TF-IDF matrices without split leakage."""

    def __init__(self, config: dict):
        ngram_range = tuple(config.get("ngram_range", [1, 2]))

        self.vectorizer = TfidfVectorizer(
            max_features=config.get("max_features", 20000),
            min_df=config.get("min_df", 2),
            max_df=config.get("max_df", 0.95),
            ngram_range=ngram_range,
            sublinear_tf=config.get("sublinear_tf", True),
            dtype="float32",
        )

        self.fitted = False

    @staticmethod
    def _prepare_text(series: pd.Series) -> list[str]:
        return series.fillna("").astype(str).tolist()

    def fit_transform(
        self,
        training_data: pd.DataFrame,
        text_column: str = "model_text",
    ):
        if text_column not in training_data.columns:
            raise ValueError(
                f"Missing text column: {text_column}"
            )

        texts = self._prepare_text(
            training_data[text_column]
        )

        matrix = self.vectorizer.fit_transform(texts)
        self.fitted = True

        return matrix

    def transform(
        self,
        dataframe: pd.DataFrame,
        text_column: str = "model_text",
    ):
        if not self.fitted:
            raise RuntimeError(
                "Fit the TF-IDF vectorizer on training data first."
            )

        if text_column not in dataframe.columns:
            raise ValueError(
                f"Missing text column: {text_column}"
            )

        return self.vectorizer.transform(
            self._prepare_text(dataframe[text_column])
        )

    def save(self, path: str | Path) -> None:
        if not self.fitted:
            raise RuntimeError(
                "Cannot save an unfitted vectorizer."
            )

        destination = Path(path)
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(self.vectorizer, destination)

    def get_feature_names(self) -> list[str]:
        if not self.fitted:
            raise RuntimeError("Vectorizer is not fitted.")

        return self.vectorizer.get_feature_names_out().tolist()
