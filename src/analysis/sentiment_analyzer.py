
from __future__ import annotations

import pandas as pd


class SentimentAnalyzer:
    """Analyzes sentiment class distribution and imbalance."""

    def analyze(
        self,
        dataframe: pd.DataFrame,
        target_column: str = "sentiment",
    ) -> dict:
        if target_column not in dataframe.columns:
            raise ValueError(
                f"Missing target column: {target_column}"
            )

        labels = dataframe[target_column].dropna()

        if labels.empty:
            return {
                "total_labelled_records": 0,
                "class_distribution": {},
                "class_percentages": {},
                "imbalance_ratio": None,
                "minority_class": None,
                "majority_class": None,
            }

        counts = labels.value_counts()
        percentages = labels.value_counts(normalize=True) * 100

        imbalance_ratio = (
            float(counts.max() / counts.min())
            if counts.min() > 0 else None
        )

        return {
            "total_labelled_records": int(len(labels)),
            "unlabelled_records": int(
                dataframe[target_column].isna().sum()
            ),
            "class_distribution": {
                str(key): int(value)
                for key, value in counts.items()
            },
            "class_percentages": {
                str(key): round(float(value), 2)
                for key, value in percentages.items()
            },
            "imbalance_ratio": imbalance_ratio,
            "minority_class": str(counts.idxmin()),
            "majority_class": str(counts.idxmax()),
        }
