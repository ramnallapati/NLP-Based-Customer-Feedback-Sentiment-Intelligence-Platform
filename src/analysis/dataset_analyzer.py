
from __future__ import annotations

from typing import Any

import pandas as pd


class DatasetAnalyzer:
    """Analyzes dataset structure, quality and statistics."""

    def analyze(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        if dataframe.empty:
            raise ValueError("Cannot analyze an empty dataset.")

        missing = dataframe.isna().sum()

        duplicate_count = int(
            dataframe.duplicated().sum()
        )

        report = {
            "row_count": int(len(dataframe)),
            "column_count": int(len(dataframe.columns)),
            "duplicate_rows": duplicate_count,
            "memory_usage_bytes": int(
                dataframe.memory_usage(deep=True).sum()
            ),
            "columns": {},
        }

        for column in dataframe.columns:
            series = dataframe[column]

            report["columns"][column] = {
                "dtype": str(series.dtype),
                "missing_count": int(series.isna().sum()),
                "missing_percentage": float(
                    series.isna().mean() * 100
                ),
                "unique_count": int(series.nunique(dropna=True)),
            }

        if "normalized_text" in dataframe.columns:
            lengths = (
                dataframe["normalized_text"]
                .fillna("")
                .astype(str)
                .str.len()
            )

            report["text_statistics"] = {
                "mean_characters": float(lengths.mean()),
                "median_characters": float(lengths.median()),
                "minimum_characters": int(lengths.min()),
                "maximum_characters": int(lengths.max()),
            }

        if "rating" in dataframe.columns:
            ratings = pd.to_numeric(
                dataframe["rating"],
                errors="coerce",
            )

            report["rating_statistics"] = {
                "mean": float(ratings.mean())
                if ratings.notna().any() else None,
                "median": float(ratings.median())
                if ratings.notna().any() else None,
                "valid_count": int(ratings.notna().sum()),
            }

        return report
