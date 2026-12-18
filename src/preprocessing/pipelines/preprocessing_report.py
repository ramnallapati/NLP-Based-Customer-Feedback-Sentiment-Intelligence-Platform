
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


class PreprocessingReport:
    """Generates quality reports for processed feedback."""

    def generate(
        self,
        original: pd.Series,
        cleaned: pd.Series,
        normalized: pd.Series,
        tokens: pd.Series,
    ) -> dict[str, Any]:
        original_lengths = original.fillna("").astype(str).str.len()
        cleaned_lengths = cleaned.fillna("").astype(str).str.len()
        normalized_lengths = normalized.fillna("").astype(str).str.len()

        empty_after_cleaning = int(
            cleaned.fillna("").astype(str).str.strip().eq("").sum()
        )

        original_nonempty = original_lengths.gt(0)

        return {
            "total_records": int(len(original)),
            "original_nonempty_records": int(
                original_nonempty.sum()
            ),
            "empty_after_cleaning": empty_after_cleaning,
            "original_average_characters": (
                float(original_lengths.mean())
                if len(original_lengths) else 0.0
            ),
            "cleaned_average_characters": (
                float(cleaned_lengths.mean())
                if len(cleaned_lengths) else 0.0
            ),
            "normalized_average_characters": (
                float(normalized_lengths.mean())
                if len(normalized_lengths) else 0.0
            ),
            "average_token_count": (
                float(tokens.map(len).mean())
                if len(tokens) else 0.0
            ),
            "zero_token_records": int(
                tokens.map(len).eq(0).sum()
            ),
            "empty_after_cleaning_rate": (
                float(empty_after_cleaning / len(original))
                if len(original) else 0.0
            ),
        }

    @staticmethod
    def save_json(
        report: dict[str, Any],
        output_path: str | Path,
    ) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            json.dumps(report, indent=4, default=str),
            encoding="utf-8",
        )

    @staticmethod
    def save_csv(
        report: dict[str, Any],
        output_path: str | Path,
    ) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        pd.DataFrame([report]).to_csv(
            path,
            index=False,
            encoding="utf-8",
        )
