
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class ValidationReport:
    total_records: int
    valid_records: int
    invalid_records: int
    missing_text: int
    empty_text: int
    duplicate_ids: int
    duplicate_text: int
    invalid_ratings: int
    missing_sentiment: int
    invalid_timestamps: int

    def to_dict(self) -> dict:
        return asdict(self)


class DatasetValidator:
    """Perform non-destructive feedback dataset validation."""

    def __init__(
        self,
        minimum_text_length: int = 1,
        maximum_text_length: int = 20000,
        rating_min: float = 1,
        rating_max: float = 5,
    ):
        self.minimum_text_length = minimum_text_length
        self.maximum_text_length = maximum_text_length
        self.rating_min = rating_min
        self.rating_max = rating_max

    def validate(
        self,
        dataframe: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport]:
        required = {"feedback_id", "review_text"}

        missing_columns = required - set(dataframe.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        df = dataframe.copy()

        text = df["review_text"].astype("string")
        missing_text_mask = text.isna()
        empty_text_mask = text.str.strip().eq("").fillna(False)

        text_length = text.str.len().fillna(0)

        invalid_text_mask = (
            missing_text_mask
            | empty_text_mask
            | (text_length < self.minimum_text_length)
            | (text_length > self.maximum_text_length)
        )

        id_text = df["feedback_id"].astype("string").str.strip()

        duplicate_id_mask = (
            id_text.duplicated(keep="first")
            | id_text.isna()
            | id_text.eq("")
        )

        normalized_text = text.str.strip().str.casefold()

        duplicate_text_mask = (
            normalized_text.duplicated(keep="first")
            & ~invalid_text_mask
        )

        if "rating" in df.columns:
            rating = pd.to_numeric(df["rating"], errors="coerce")

            invalid_rating_mask = (
                rating.notna()
                & ~rating.between(
                    self.rating_min,
                    self.rating_max,
                    inclusive="both",
                )
            )
        else:
            invalid_rating_mask = pd.Series(
                False,
                index=df.index,
            )

        if "created_at" in df.columns:
            timestamp = df["created_at"]

            invalid_timestamp_mask = (
                timestamp.notna()
                & pd.to_datetime(
                    timestamp,
                    errors="coerce",
                    utc=True,
                ).isna()
            )
        else:
            invalid_timestamp_mask = pd.Series(
                False,
                index=df.index,
            )

        invalid_mask = (
            invalid_text_mask
            | duplicate_id_mask
            | duplicate_text_mask
            | invalid_rating_mask
            | invalid_timestamp_mask
        )

        valid_data = df.loc[~invalid_mask].copy()

        invalid_data = df.loc[invalid_mask].copy()

        invalid_data["validation_errors"] = [
            [
                error
                for error, mask in [
                    ("missing_or_empty_text", invalid_text_mask),
                    ("duplicate_or_missing_id", duplicate_id_mask),
                    ("duplicate_text", duplicate_text_mask),
                    ("invalid_rating", invalid_rating_mask),
                    ("invalid_timestamp", invalid_timestamp_mask),
                ]
                if bool(mask.loc[index])
            ]
            for index in invalid_data.index
        ]

        report = ValidationReport(
            total_records=len(df),
            valid_records=len(valid_data),
            invalid_records=len(invalid_data),
            missing_text=int(missing_text_mask.sum()),
            empty_text=int(empty_text_mask.sum()),
            duplicate_ids=int(duplicate_id_mask.sum()),
            duplicate_text=int(duplicate_text_mask.sum()),
            invalid_ratings=int(invalid_rating_mask.sum()),
            missing_sentiment=int(
                df["sentiment"].isna().sum()
            ) if "sentiment" in df.columns else len(df),
            invalid_timestamps=int(
                invalid_timestamp_mask.sum()
            ),
        )

        return (
            valid_data.reset_index(drop=True),
            invalid_data.reset_index(drop=True),
            report,
        )
