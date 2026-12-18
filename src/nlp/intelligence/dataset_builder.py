
"""Create annotation-ready data from preprocessed customer feedback."""

from pathlib import Path

import pandas as pd

from src.nlp.intelligence.label_schema import (
    EMOTION_LABELS,
    TOPIC_LABELS,
    normalize_label,
)


class IntelligenceDatasetBuilder:
    """Prepare feedback records for emotion and topic annotation."""

    REQUIRED_COLUMNS = {"normalized_text"}

    def __init__(self, text_column: str = "normalized_text") -> None:
        self.text_column = text_column

    def build_template(self, input_path: str | Path) -> pd.DataFrame:
        """Load preprocessed feedback and create blank annotation columns."""
        path = Path(input_path)

        if not path.exists():
            raise FileNotFoundError(f"Input dataset not found: {path}")

        dataframe = pd.read_csv(path)

        if self.text_column not in dataframe.columns:
            raise ValueError(
                f"Missing text column '{self.text_column}'. "
                f"Available columns: {list(dataframe.columns)}"
            )

        dataframe = dataframe.copy()
        dataframe[self.text_column] = (
            dataframe[self.text_column].fillna("").astype(str).str.strip()
        )
        dataframe = dataframe[dataframe[self.text_column] != ""].copy()

        if dataframe.empty:
            raise ValueError("No usable feedback text found.")

        if "emotion_label" not in dataframe.columns:
            dataframe["emotion_label"] = ""

        if "topic_label" not in dataframe.columns:
            dataframe["topic_label"] = ""

        # Normalize existing annotations without inventing labels.
        dataframe["emotion_label"] = dataframe["emotion_label"].apply(
            normalize_label
        )
        dataframe["topic_label"] = dataframe["topic_label"].apply(normalize_label)

        dataframe["emotion_annotation_status"] = dataframe[
            "emotion_label"
        ].apply(lambda value: "annotated" if value else "pending")

        dataframe["topic_annotation_status"] = dataframe[
            "topic_label"
        ].apply(lambda value: "annotated" if value else "pending")

        return dataframe

    def save_template(
        self,
        dataframe: pd.DataFrame,
        output_path: str | Path,
    ) -> Path:
        """Persist annotation template as CSV."""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(output, index=False)
        return output

    @staticmethod
    def allowed_labels() -> dict[str, list[str]]:
        """Return the approved label vocabulary for annotators."""
        return {
            "emotion_labels": sorted(EMOTION_LABELS),
            "topic_labels": sorted(TOPIC_LABELS),
        }
