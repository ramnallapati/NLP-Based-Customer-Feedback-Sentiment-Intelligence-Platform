
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


class EDAReport:
    """Combines dataset and sentiment analysis into one report."""

    def __init__(self, output_directory: str | Path):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    def save(
        self,
        dataset_report: dict,
        sentiment_report: dict,
        output_name: str = "phase6_eda_report",
    ) -> Path:
        report = {
            "phase": 6,
            "dataset_analysis": dataset_report,
            "sentiment_analysis": sentiment_report,
        }

        json_path = (
            self.output_directory
            / f"{output_name}.json"
        )

        json_path.write_text(
            json.dumps(
                report,
                indent=4,
                default=str,
            ),
            encoding="utf-8",
        )

        return json_path

    def save_distribution(
        self,
        dataframe: pd.DataFrame,
        output_name: str = "sentiment_distribution.csv",
    ) -> Path:
        if "sentiment" not in dataframe.columns:
            raise ValueError(
                "Sentiment column is missing."
            )

        distribution = (
            dataframe["sentiment"]
            .value_counts(dropna=False)
            .rename_axis("sentiment")
            .reset_index(name="record_count")
        )

        output_path = self.output_directory / output_name

        distribution.to_csv(
            output_path,
            index=False,
            encoding="utf-8",
        )

        return output_path
