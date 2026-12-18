
from __future__ import annotations

import pandas as pd


class SentimentLabelGenerator:
    """Generates sentiment targets from trusted labels or ratings."""

    def __init__(self, config: dict):
        self.config = config

        self.allowed_labels = {
            str(label).strip().lower()
            for label in config["allowed_labels"]
        }

        self.rating_mapping = {
            label: set(values)
            for label, values in config["rating_mapping"].items()
        }

    def transform(
        self,
        dataframe: pd.DataFrame,
        sentiment_column: str = "sentiment",
        rating_column: str = "rating",
    ) -> pd.DataFrame:
        result = dataframe.copy()

        existing_priority = self.config.get(
            "existing_label_priority",
            True,
        )

        strategy = self.config.get(
            "strategy",
            "existing_or_rating",
        )

        existing = (
            result[sentiment_column]
            if sentiment_column in result.columns
            else pd.Series(None, index=result.index)
        )

        existing = existing.astype("string").str.strip().str.lower()

        valid_existing = existing.where(
            existing.isin(self.allowed_labels)
        )

        rating_labels = pd.Series(
            None,
            index=result.index,
            dtype="object",
        )

        if rating_column in result.columns:
            ratings = pd.to_numeric(
                result[rating_column],
                errors="coerce",
            )

            for label, values in self.rating_mapping.items():
                rating_labels.loc[
                    ratings.isin(values)
                ] = label

        if strategy == "existing":
            labels = valid_existing

        elif strategy == "rating":
            labels = rating_labels

        elif strategy == "existing_or_rating":
            if existing_priority:
                labels = valid_existing.fillna(rating_labels)
            else:
                labels = rating_labels.fillna(valid_existing)

        else:
            raise ValueError(
                f"Unsupported label strategy: {strategy}"
            )

        result["sentiment"] = labels.astype("string")
        result["label_source"] = "unlabelled"

        if sentiment_column in dataframe.columns:
            trusted_mask = valid_existing.notna()

            if strategy == "existing":
                result.loc[trusted_mask, "label_source"] = (
                    "existing"
                )

            elif strategy == "existing_or_rating" and existing_priority:
                result.loc[trusted_mask, "label_source"] = (
                    "existing"
                )

        rating_mask = (
            result["sentiment"].notna()
            & result["label_source"].eq("unlabelled")
        )

        result.loc[rating_mask, "label_source"] = "rating_derived"

        return result
