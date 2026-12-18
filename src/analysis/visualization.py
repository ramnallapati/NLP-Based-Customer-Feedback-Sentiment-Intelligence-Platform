
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class EDAVisualizer:
    """Creates EDA plots and saves them as PNG files."""

    def __init__(self, output_directory: str | Path):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _save(self, filename: str) -> None:
        plt.tight_layout()
        plt.savefig(
            self.output_directory / filename,
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    def sentiment_distribution(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        if "sentiment" not in dataframe.columns:
            return

        data = dataframe["sentiment"].dropna()

        if data.empty:
            return

        plt.figure(figsize=(8, 5))
        sns.countplot(
            data=data.to_frame(),
            x="sentiment",
            order=data.value_counts().index,
        )
        plt.title("Customer Feedback Sentiment Distribution")
        plt.xlabel("Sentiment")
        plt.ylabel("Number of Reviews")
        self._save("sentiment_distribution.png")

    def rating_distribution(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        if "rating" not in dataframe.columns:
            return

        ratings = pd.to_numeric(
            dataframe["rating"],
            errors="coerce",
        ).dropna()

        if ratings.empty:
            return

        plt.figure(figsize=(8, 5))
        sns.countplot(x=ratings)
        plt.title("Customer Rating Distribution")
        plt.xlabel("Rating")
        plt.ylabel("Number of Reviews")
        self._save("rating_distribution.png")

    def text_length_distribution(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        if "normalized_text" not in dataframe.columns:
            return

        lengths = (
            dataframe["normalized_text"]
            .fillna("")
            .astype(str)
            .str.len()
        )

        plt.figure(figsize=(9, 5))
        sns.histplot(lengths, bins=40, kde=True)
        plt.title("Review Character Length Distribution")
        plt.xlabel("Characters")
        plt.ylabel("Frequency")
        self._save("text_length_distribution.png")

    def word_count_distribution(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        if "normalized_text" not in dataframe.columns:
            return

        counts = (
            dataframe["normalized_text"]
            .fillna("")
            .astype(str)
            .str.split()
            .str.len()
        )

        plt.figure(figsize=(9, 5))
        sns.histplot(counts, bins=40, kde=True)
        plt.title("Review Word Count Distribution")
        plt.xlabel("Words")
        plt.ylabel("Frequency")
        self._save("word_count_distribution.png")

    def missing_values(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        missing = (
            dataframe.isna().mean() * 100
        ).sort_values(ascending=False)

        missing = missing[missing > 0]

        if missing.empty:
            return

        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=missing.values,
            y=missing.index,
        )
        plt.title("Missing Values by Column")
        plt.xlabel("Missing Values (%)")
        plt.ylabel("Column")
        self._save("missing_values.png")

    def generate(self, dataframe: pd.DataFrame) -> None:
        self.sentiment_distribution(dataframe)
        self.rating_distribution(dataframe)
        self.text_length_distribution(dataframe)
        self.word_count_distribution(dataframe)
        self.missing_values(dataframe)
