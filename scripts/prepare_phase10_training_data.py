
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
PHASE10_DIR = BASE_DIR / "data" / "processed" / "phase10"

SAMPLE_FILE = PHASE10_DIR / "feedback_annotation_sample_annotated.csv"
REFUND_FILE = PHASE10_DIR / "refund_candidates_annotated.csv"
OUTPUT_FILE = PHASE10_DIR / "phase10_training_data.csv"

REQUIRED_COLUMNS = {"emotion_label", "topic_label"}

def main():
    for path in [SAMPLE_FILE, REFUND_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    sample = pd.read_csv(SAMPLE_FILE)
    refund = pd.read_csv(REFUND_FILE)

    for name, df in [("sample", sample), ("refund candidates", refund)]:
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

    combined = pd.concat([sample, refund], ignore_index=True)

    # Remove duplicate reviews.
    text_column = next(
        (col for col in ["normalized_text", "text", "review_text"]
         if col in combined.columns),
        None
    )

    if text_column is None:
        raise ValueError("Could not find a review text column.")

    combined = combined.drop_duplicates(
        subset=[text_column], keep="first"
    )

    # Remove records without both labels.
    combined = combined.dropna(
        subset=["emotion_label", "topic_label"]
    )

    combined.to_csv(OUTPUT_FILE, index=False)

    print("\nCombined dataset saved:", OUTPUT_FILE)
    print("Total records:", len(combined))

    print("\nEmotion distribution:")
    print(combined["emotion_label"].value_counts())

    print("\nTopic distribution:")
    print(combined["topic_label"].value_counts())

    print("\nClasses with fewer than 2 records:")
    for column in ["emotion_label", "topic_label"]:
        counts = combined[column].value_counts()
        insufficient = counts[counts < 2]
        print(f"{column}:")
        print(insufficient if not insufficient.empty else "None")

if __name__ == "__main__":
    main()
