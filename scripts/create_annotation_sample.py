
"""Create a reproducible sample for manual Phase 10 annotation."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/phase10/feedback_annotation_template.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/phase10/feedback_annotation_sample.csv"
)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required = {"normalized_text", "emotion_label", "topic_label"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Exclude empty feedback.
    df = df.dropna(subset=["normalized_text"]).copy()
    df["normalized_text"] = df["normalized_text"].astype(str).str.strip()
    df = df[df["normalized_text"].ne("")]

    # Select a reproducible sample.
    sample_size = min(400, len(df))
    sample = df.sample(n=sample_size, random_state=42).copy()

    # Ensure annotation columns are blank.
    sample["emotion_label"] = ""
    sample["topic_label"] = ""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"Created annotation sample: {OUTPUT_FILE}")
    print(f"Records to annotate: {len(sample)}")
    print("Fill emotion_label and topic_label manually.")


if __name__ == "__main__":
    main()
