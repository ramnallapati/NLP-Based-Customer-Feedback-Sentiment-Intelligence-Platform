
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


logger = logging.getLogger(__name__)


class DatasetProfiler:
    """Generate statistical profiles and EDA artifacts."""

    def __init__(
        self,
        output_directory: str | Path = "artifacts/reports/phase3",
    ):
        self.project_root = Path(__file__).resolve().parents[3]

        output_path = Path(output_directory)

        if not output_path.is_absolute():
            output_path = self.project_root / output_path

        self.output_directory = output_path
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.chart_directory = self.output_directory / "charts"
        self.chart_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """Convert pandas and NumPy values into JSON-safe values."""

        if isinstance(value, dict):
            return {
                str(key): DatasetProfiler._json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [
                DatasetProfiler._json_safe(item)
                for item in value
            ]

        if isinstance(value, tuple):
            return [
                DatasetProfiler._json_safe(item)
                for item in value
            ]

        if isinstance(value, (np.integer,)):
            return int(value)

        if isinstance(value, (np.floating,)):
            return float(value) if np.isfinite(value) else None

        if isinstance(value, (np.bool_,)):
            return bool(value)

        if pd.isna(value):
            return None

        return value

    def basic_profile(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """Generate a general dataset profile."""

        if dataframe.empty:
            raise ValueError("Cannot profile an empty dataset.")

        missing = dataframe.isna().sum()

        profile = {
            "dataset_overview": {
                "total_records": len(dataframe),
                "total_columns": len(dataframe.columns),
                "memory_usage_mb": round(
                    dataframe.memory_usage(deep=True).sum()
                    / (1024 * 1024),
                    3,
                ),
            },
            "columns": {},
            "missing_values": {},
            "duplicate_records": {
                "full_row_duplicates": int(
                    dataframe.duplicated().sum()
                ),
            },
        }

        for column in dataframe.columns:
            profile["columns"][column] = {
                "data_type": str(dataframe[column].dtype),
                "unique_values": int(
                    dataframe[column].nunique(dropna=True)
                ),
                "missing_count": int(missing[column]),
                "missing_percentage": round(
                    missing[column] / len(dataframe) * 100,
                    2,
                ),
            }

        profile["missing_values"] = {
            column: int(count)
            for column, count in missing.items()
            if count > 0
        }

        return self._json_safe(profile)

    def text_profile(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """Calculate feedback text statistics."""

        if "review_text" not in dataframe.columns:
            raise ValueError("review_text column is required.")

        text = dataframe["review_text"].astype("string")

        valid_text = text.dropna().str.strip()
        valid_text = valid_text[valid_text.ne("")]

        character_lengths = valid_text.str.len()
        word_counts = valid_text.str.split().str.len()

        def calculate_statistics(series: pd.Series) -> dict:
            if series.empty:
                return {
                    "count": 0,
                    "mean": None,
                    "median": None,
                    "minimum": None,
                    "maximum": None,
                    "standard_deviation": None,
                }

            return {
                "count": int(series.count()),
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
                "minimum": int(series.min()),
                "maximum": int(series.max()),
                "standard_deviation": round(
                    float(series.std(ddof=0)),
                    2,
                ),
            }

        return {
            "non_empty_feedback": len(valid_text),
            "character_length": calculate_statistics(
                character_lengths
            ),
            "word_count": calculate_statistics(word_counts),
        }

    def category_distribution(
        self,
        dataframe: pd.DataFrame,
        column: str,
    ) -> dict[str, Any]:
        """Calculate categorical value distributions."""

        if column not in dataframe.columns:
            return {}

        counts = dataframe[column].value_counts(
            dropna=False
        )

        return {
            "column": column,
            "distribution": {
                str(key) if pd.notna(key) else "Missing": int(value)
                for key, value in counts.items()
            },
        }

    def rating_profile(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """Analyze customer rating statistics."""

        if "rating" not in dataframe.columns:
            return {}

        ratings = pd.to_numeric(
            dataframe["rating"],
            errors="coerce",
        ).dropna()

        if ratings.empty:
            return {
                "count": 0,
                "mean": None,
                "median": None,
                "distribution": {},
            }

        return {
            "count": int(ratings.count()),
            "mean": round(float(ratings.mean()), 2),
            "median": round(float(ratings.median()), 2),
            "minimum": float(ratings.min()),
            "maximum": float(ratings.max()),
            "distribution": {
                str(key): int(value)
                for key, value in ratings.value_counts().sort_index().items()
            },
        }

    def date_profile(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """Analyze feedback timestamps."""

        if "created_at" not in dataframe.columns:
            return {}

        dates = pd.to_datetime(
            dataframe["created_at"],
            errors="coerce",
            utc=True,
        ).dropna()

        if dates.empty:
            return {
                "valid_timestamps": 0,
                "minimum_date": None,
                "maximum_date": None,
            }

        return {
            "valid_timestamps": int(len(dates)),
            "minimum_date": dates.min().isoformat(),
            "maximum_date": dates.max().isoformat(),
        }

    def generate_charts(
        self,
        dataframe: pd.DataFrame,
    ) -> list[str]:
        """Generate exploratory data visualizations."""

        sns.set_theme(style="whitegrid")

        generated_files: list[str] = []

        if "sentiment" in dataframe.columns:
            sentiment = dataframe["sentiment"].dropna()

            if not sentiment.empty:
                fig, ax = plt.subplots(figsize=(9, 5))

                order = sentiment.value_counts().index

                sns.countplot(
                    data=dataframe,
                    x="sentiment",
                    order=order,
                    ax=ax,
                )

                ax.set_title("Customer Sentiment Distribution")
                ax.set_xlabel("Sentiment")
                ax.set_ylabel("Number of Reviews")

                fig.tight_layout()

                path = self.chart_directory / "sentiment_distribution.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)

                generated_files.append(str(path))

        if "rating" in dataframe.columns:
            ratings = pd.to_numeric(
                dataframe["rating"],
                errors="coerce",
            ).dropna()

            if not ratings.empty:
                fig, ax = plt.subplots(figsize=(9, 5))

                sns.countplot(
                    x=ratings,
                    ax=ax,
                )

                ax.set_title("Customer Rating Distribution")
                ax.set_xlabel("Rating")
                ax.set_ylabel("Number of Reviews")

                fig.tight_layout()

                path = self.chart_directory / "rating_distribution.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)

                generated_files.append(str(path))

        if "review_text" in dataframe.columns:
            text = dataframe["review_text"].dropna()

            lengths = text.astype("string").str.len()

            if not lengths.empty:
                fig, ax = plt.subplots(figsize=(9, 5))

                sns.histplot(
                    lengths,
                    bins=40,
                    kde=True,
                    ax=ax,
                )

                ax.set_title("Customer Feedback Character Length")
                ax.set_xlabel("Characters")
                ax.set_ylabel("Frequency")

                fig.tight_layout()

                path = self.chart_directory / "text_length_distribution.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)

                generated_files.append(str(path))

        if "created_at" in dataframe.columns:
            dates = pd.to_datetime(
                dataframe["created_at"],
                errors="coerce",
                utc=True,
            ).dropna()

            if not dates.empty:
                daily_counts = (
                    dates.dt.floor("D")
                    .value_counts()
                    .sort_index()
                )

                fig, ax = plt.subplots(figsize=(11, 5))

                daily_counts.plot(
                    ax=ax,
                    linewidth=1.5,
                )

                ax.set_title("Feedback Volume Over Time")
                ax.set_xlabel("Date")
                ax.set_ylabel("Feedback Count")

                fig.tight_layout()

                path = self.chart_directory / "feedback_over_time.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)

                generated_files.append(str(path))

        return generated_files

    def profile(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """Generate a complete profiling report."""

        logger.info("Starting dataset profiling.")

        report = {
            "basic_profile": self.basic_profile(dataframe),
            "text_profile": self.text_profile(dataframe),
            "sentiment_distribution": self.category_distribution(
                dataframe,
                "sentiment",
            ),
            "rating_profile": self.rating_profile(dataframe),
            "source_distribution": self.category_distribution(
                dataframe,
                "source",
            ),
            "date_profile": self.date_profile(dataframe),
        }

        charts = self.generate_charts(dataframe)

        report["generated_charts"] = charts

        report_path = self.output_directory / "dataset_profile.json"

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(
                self._json_safe(report),
                file,
                indent=4,
                ensure_ascii=False,
            )

        missing_report = (
            dataframe.isna()
            .sum()
            .rename("missing_count")
            .to_frame()
        )

        missing_report["missing_percentage"] = (
            missing_report["missing_count"]
            / len(dataframe)
            * 100
        ).round(2)

        missing_report.to_csv(
            self.output_directory / "missing_values.csv"
        )

        if "sentiment" in dataframe.columns:
            sentiment_report = (
                dataframe["sentiment"]
                .value_counts(dropna=False)
                .rename_axis("sentiment")
                .reset_index(name="count")
            )

            sentiment_report.to_csv(
                self.output_directory / "sentiment_distribution.csv",
                index=False,
            )

        logger.info(
            "Profiling completed. Report saved to %s",
            report_path,
        )

        return report
