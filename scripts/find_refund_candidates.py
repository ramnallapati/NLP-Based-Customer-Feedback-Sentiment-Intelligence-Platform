
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/processed/phase10/feedback_annotation_template.csv"
OUTPUT = ROOT / "data/processed/phase10/refund_candidates.csv"

TERMS = (
    r"\brefund\w*\b|"
    r"\breimburse\w*\b|"
    r"\bmoney\s+back\b|"
    r"\breturn\w*\s+(?:my\s+)?money\b|"
    r"\bcredited\s+back\b|"
    r"\bpayment\s+reversal\b"
)

def main():
    df = pd.read_csv(SOURCE)

    text_col = "normalized_text"
    if text_col not in df.columns:
        raise ValueError(f"Missing {text_col}. Columns: {df.columns.tolist()}")

    mask = df[text_col].fillna("").astype(str).str.contains(
        TERMS, case=False, regex=True
    )

    candidates = df.loc[mask].copy()

    candidates["emotion_label"] = ""
    candidates["topic_label"] = ""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print("Refund-related candidates:", len(candidates))
    print("Saved:", OUTPUT)

    print("\nReview these records manually.")
    print(candidates[[text_col]].head(10).to_string(index=False))

if __name__ == "__main__":
    main()
