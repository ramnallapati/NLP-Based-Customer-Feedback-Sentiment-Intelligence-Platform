
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


class DatasetSplitter:
    """Creates reproducible train, validation and test splits."""

    def __init__(self, config: dict):
        self.config = config

    def split(
        self,
        dataframe: pd.DataFrame,
        target_column: str = "sentiment",
    ) -> dict[str, pd.DataFrame]:
        if dataframe.empty:
            raise ValueError("Cannot split an empty dataset.")

        if target_column not in dataframe.columns:
            raise ValueError(
                f"Missing target column: {target_column}"
            )

        data = dataframe.dropna(
            subset=[target_column]
        ).copy()

        if data.empty:
            raise ValueError(
                "No labelled records are available."
            )

        train_size = float(self.config["train_size"])
        validation_size = float(self.config["validation_size"])
        test_size = float(self.config["test_size"])

        if not abs(
            train_size + validation_size + test_size - 1.0
        ) < 1e-9:
            raise ValueError(
                "Train, validation and test sizes must sum to 1."
            )

        if min(train_size, validation_size, test_size) <= 0:
            raise ValueError("All split sizes must be positive.")

        random_state = self.config.get("random_state", 42)

        stratify = None

        if self.config.get("stratify", True):
            counts = data[target_column].value_counts()

            # Each class must have at least 3 records for
            # a three-way stratified split.
            if len(counts) > 1 and counts.min() >= 3:
                stratify = data[target_column]

        train, remaining = train_test_split(
            data,
            train_size=train_size,
            random_state=random_state,
            stratify=stratify,
        )

        relative_test_size = test_size / (
            validation_size + test_size
        )

        remaining_stratify = None

        if stratify is not None:
            remaining_counts = remaining[
                target_column
            ].value_counts()

            if (
                len(remaining_counts) > 1
                and remaining_counts.min() >= 2
            ):
                remaining_stratify = remaining[target_column]

        validation, test = train_test_split(
            remaining,
            test_size=relative_test_size,
            random_state=random_state,
            stratify=remaining_stratify,
        )

        return {
            "train": train.copy(),
            "validation": validation.copy(),
            "test": test.copy(),
        }
