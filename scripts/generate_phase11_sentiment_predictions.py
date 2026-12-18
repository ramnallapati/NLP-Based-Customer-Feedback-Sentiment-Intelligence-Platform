
"""Generate standardized Phase 11 sentiment predictions.

Uses:
- Phase 9: optimized LogisticRegression model
- Phase 8: trained DistilBERT checkpoint

Does not retrain either model.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PHASE6_DIR = PROJECT_ROOT / "data" / "processed" / "phase6"
FEATURE_DIR = PROJECT_ROOT / "artifacts" / "features" / "phase6"

PHASE9_MODEL = (
    PROJECT_ROOT / "artifacts" / "models" / "phase9" / "best_model.joblib"
)

PHASE8_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "models" / "phase8" / "distilbert"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation" / "phase11" / "sentiment"

SPLITS = ("validation", "test")

EXPECTED_LABELS = {"negative", "neutral", "positive"}
BATCH_SIZE = 32
MAX_LENGTH = 128


def load_split(split_name: str) -> pd.DataFrame:
    """Load and validate a Phase 6 validation/test dataset."""

    csv_path = PHASE6_DIR / f"{split_name}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = {"feedback_id", "normalized_text", "sentiment"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {sorted(missing)}"
        )

    df = df.copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

    if df["feedback_id"].isna().any():
        raise ValueError(f"{split_name}: feedback_id contains missing values.")

    if df["feedback_id"].duplicated().any():
        raise ValueError(f"{split_name}: duplicate feedback_id values found.")

    if df["normalized_text"].isna().any():
        raise ValueError(f"{split_name}: normalized_text contains missing values.")

    if df["sentiment"].isna().any():
        raise ValueError(f"{split_name}: sentiment contains missing values.")

    actual_labels = set(df["sentiment"].unique())

    if actual_labels != EXPECTED_LABELS:
        raise ValueError(
            f"{split_name}: unexpected sentiment labels: {actual_labels}"
        )

    if df["normalized_text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{split_name}: empty normalized_text values found.")

    return df


def save_predictions(
    df: pd.DataFrame,
    predictions: np.ndarray,
    confidences: np.ndarray,
    output_path: Path,
) -> None:
    """Save predictions in the standardized Phase 11 schema."""

    result = pd.DataFrame(
        {
            "sample_id": df["feedback_id"].values,
            "text": df["normalized_text"].values,
            "y_true": df["sentiment"].values,
            "y_pred": predictions,
            "confidence": confidences,
        }
    )

    if len(result) != len(df):
        raise ValueError("Prediction count does not match input row count.")

    if result[["sample_id", "text", "y_true", "y_pred", "confidence"]].isna().any().any():
        raise ValueError("Generated predictions contain missing values.")

    if result["sample_id"].duplicated().any():
        raise ValueError("Generated predictions contain duplicate sample IDs.")

    if not set(result["y_pred"].unique()).issubset(EXPECTED_LABELS):
        raise ValueError("Model generated unexpected sentiment labels.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    print(
        f"Saved: {output_path.relative_to(PROJECT_ROOT)} "
        f"({len(result)} records)"
    )


def generate_phase9_predictions() -> None:
    """Generate predictions using the saved Phase 9 model."""

    print("\n=== PHASE 9: TRADITIONAL ML ===")

    if not PHASE9_MODEL.exists():
        raise FileNotFoundError(f"Phase 9 model not found: {PHASE9_MODEL}")

    model = joblib.load(PHASE9_MODEL)

    if not hasattr(model, "predict_proba"):
        raise TypeError("Phase 9 model does not support predict_proba().")

    model_classes = {
        str(label).strip().lower() for label in model.classes_
    }

    if model_classes != EXPECTED_LABELS:
        raise ValueError(
            f"Unexpected Phase 9 model classes: {model_classes}"
        )

    for split_name in SPLITS:
        df = load_split(split_name)

        matrix_path = FEATURE_DIR / f"{split_name}_tfidf.npz"

        if not matrix_path.exists():
            raise FileNotFoundError(f"TF-IDF matrix not found: {matrix_path}")

        matrix = load_npz(matrix_path)

        if matrix.shape[0] != len(df):
            raise ValueError(
                f"{split_name}: matrix rows {matrix.shape[0]} "
                f"do not match dataset rows {len(df)}."
            )

        if matrix.shape[1] != model.n_features_in_:
            raise ValueError(
                f"{split_name}: matrix has {matrix.shape[1]} features, "
                f"but model expects {model.n_features_in_}."
            )

        predictions = model.predict(matrix)
        probabilities = model.predict_proba(matrix)
        confidences = probabilities.max(axis=1)

        predictions = np.asarray(
            [str(label).strip().lower() for label in predictions]
        )

        output_path = (
            OUTPUT_DIR / f"{split_name}_traditional.csv"
        )

        save_predictions(df, predictions, confidences, output_path)


def generate_transformer_predictions() -> None:
    """Generate predictions using the saved Phase 8 DistilBERT model."""

    print("\n=== PHASE 8: DISTILBERT ===")

    if not PHASE8_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"DistilBERT checkpoint not found: {PHASE8_CHECKPOINT}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(PHASE8_CHECKPOINT),
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(PHASE8_CHECKPOINT),
        local_files_only=True,
    )

    model.to(device)
    model.eval()

    id2label = {
        int(key): str(value).strip().lower()
        for key, value in model.config.id2label.items()
    }

    expected_ids = set(range(len(id2label)))

    if set(id2label.keys()) != expected_ids:
        raise ValueError(f"Invalid DistilBERT id2label mapping: {id2label}")

    if set(id2label.values()) != EXPECTED_LABELS:
        raise ValueError(
            f"Unexpected DistilBERT labels: {id2label}"
        )

    if model.config.num_labels != len(id2label):
        raise ValueError(
            "DistilBERT num_labels does not match its id2label mapping."
        )

    print(f"Label mapping: {id2label}")

    for split_name in SPLITS:
        df = load_split(split_name)

        texts = df["normalized_text"].astype(str).tolist()

        all_predictions = []
        all_confidences = []

        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start : start + BATCH_SIZE]

            encoded = tokenizer(
                batch_texts,
                max_length=MAX_LENGTH,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            with torch.no_grad():
                outputs = model(**encoded)
                probabilities = torch.softmax(
                    outputs.logits,
                    dim=-1,
                )

                confidence_values, predicted_ids = (
                    probabilities.max(dim=-1)
                )

            for predicted_id in predicted_ids.cpu().tolist():
                all_predictions.append(id2label[predicted_id])

            all_confidences.extend(
                confidence_values.cpu().tolist()
            )

        output_path = (
            OUTPUT_DIR / f"{split_name}_transformer.csv"
        )

        save_predictions(
            df=df,
            predictions=np.asarray(all_predictions),
            confidences=np.asarray(all_confidences),
            output_path=output_path,
        )


def main() -> None:
    print("Starting Phase 11 sentiment prediction generation.")

    generate_phase9_predictions()
    generate_transformer_predictions()

    print("\nAll four sentiment prediction files generated successfully.")


if __name__ == "__main__":
    main()
