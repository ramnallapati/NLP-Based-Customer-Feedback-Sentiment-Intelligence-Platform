
from __future__ import annotations

import pandas as pd


class MetadataFeatureExtractor:
    """Extracts safe metadata features from customer feedback."""

    def transform(
        self,
        dataframe: pd.DataFrame,
        date_column: str = "created_at",
        rating_column: str = "rating",
    ) -> pd.DataFrame:
        result = dataframe.copy()

        if rating_column in result.columns:
            ratings = pd.to_numeric(
                result[rating_column],
                errors="coerce",
            )

            result["rating_numeric"] = ratings
            result["rating_missing"] = ratings.isna().astype(int)

        if date_column in result.columns:
            dates = pd.to_datetime(
                result[date_column],
                errors="coerce",
                utc=True,
            )

            result["review_year"] = dates.dt.year
            result["review_month"] = dates.dt.month
            result["review_day_of_week"] = dates.dt.dayofweek
            result["review_hour"] = dates.dt.hour
            result["review_date_missing"] = (
                dates.isna().astype(int)
            )

        # IDs are retained for audit and grouping, not model input.
        return result
