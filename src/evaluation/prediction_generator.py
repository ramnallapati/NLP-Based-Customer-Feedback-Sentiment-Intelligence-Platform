
"""Generate Phase 11 sentiment predictions from trained models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "phase6"
FEATURE_DIR = PROJECT_ROOT / "artifacts" / "features" / "phase6"
TRADITIONAL_MODEL = PROJECT_ROOT / "artifacts" / "models" / "phase9" / "best_model.joblib"
VECTORIZER_PATH = FEATURE_DIR / "tfidf_vectorizer.joblib"
TRANSFORMER_DIR = PROJECT_ROOT / "artifacts" / "models" / "phase8" / "distilbert"

OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation" / "phase11" / "sentiment"

OUTPUT_COLUMNS = [
    "sample_id",
    "text",
    "y_true",
    "y_pred",
    "confidence",
]


def load_split(split_name: str) -> pd.DataFrame:
    """Load and validate a Phase 6 validation or test dataset."""

    if split_name not in {"validation", "test"}:
        raise ValueError(f"Unsupported split: {split_name}")

    path = DATA_DIR / f"{split_name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required = {
        "feedback_id",
        "normalized_text",
        "sentiment",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    df = df.dropna(subset=["feedback_id", "normalized_text", "sentiment"]).copy()

    df["normalized_text"] = df["normalized_text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

    df = df[df["normalized_text"].ne("") & df["sentiment"].ne("")]

    if df.empty:
        raise ValueError(f"No usable records found in {path}")

    if df["feedback_id"].duplicated().any():
        raise ValueError(f"Duplicate feedback_id values found in {path}")

    return df.reset_index(drop=True)


def get_confidence(model: Any, features: Any, predictions: np.ndarray) -> np.ndarray:
    """Extract confidence from a classifier when supported."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        return np.max(probabilities, axis=1).astype(float)

    if hasattr(model, "decision_function"):
        scores = model.decision_function(features)

        if scores.ndim == 1:
            probabilities = 1.0 / (1.0 + np.exp(-scores))
            return np.maximum(probabilities, 1.0 - probabilities)

        probabilities = softmax(scores, axis=1)
        return np.max(probabilities, axis=1).astype(float)

    # Do not invent a confidence score when the model does not provide one.
    return np.full(len(predictions), np.nan, dtype=float)


def generate_traditional_predictions(
    df: pd.DataFrame,
    split_name: str,
) -> Path:
    """Generate predictions using the Phase 9 best traditional model."""

    if not TRADITIONAL_MODEL.exists():
        raise FileNotFoundError(f"Model not found: {TRADITIONAL_MODEL}")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(f"Vectorizer not found: {VECTORIZER_PATH}")

    model = joblib.load(TRADITIONAL_MODEL)
    vectorizer = joblib.load(VECTORIZER_PATH)

    texts = df["normalized_text"].tolist()
    features = vectorizer.transform(texts)

    predictions = np.asarray(model.predict(features)).astype(str)
    confidence = get_confidence(model, features, predictions)

    output = pd.DataFrame(
        {
            "sample_id": df["feedback_id"].astype(str),
            "text": texts,
            "y_true": df["sentiment"].values,
            "y_pred": predictions,
            "confidence": confidence,
        }
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{split_name}_traditional.csv"
    output[OUTPUT_COLUMNS].to_csv(output_path, index=False)

    print(f"Generated: {output_path}")
    print(f"Rows: {len(output)}")

    return output_path


def load_transformer():
    """Load the saved Phase 8 DistilBERT model and tokenizer."""

    if not TRANSFORMER_DIR.exists():
        raise FileNotFoundError(f"Transformer directory not found: {TRANSFORMER_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(str(TRANSFORMER_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(TRANSFORMER_DIR)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


def generate_transformer_predictions(
    df: pd.DataFrame,
    split_name: str,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int = 32,
) -> Path:
    """Generate predictions using the saved Phase 8 transformer."""

    texts = df["normalized_text"].tolist()
    predictions: list[str] = []
    confidences: list[float] = []

    id2label = model.config.id2label

    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )

            encoded = {key: value.to(device) for key, value in encoded.items()}

            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1)

            confidence_values, predicted_ids = probabilities.max(dim=-1)

            for predicted_id in predicted_ids.cpu().tolist():
                label = id2label.get(predicted_id, id2label.get(str(predicted_id)))

                if label is None:
                    raise ValueError(
                        f"Missing transformer label mapping for ID {predicted_id}. "
                        "Check the model config.json."
                    )

                predictions.append(str(label).lower())

            confidences.extend(confidence_values.cpu().tolist())

    output = pd.DataFrame(
        {
            "sample_id": df["feedback_id"].astype(str),
            "text": texts,
            "y_true": df["sentiment"].values,
            "y_pred": predictions,
            "confidence": confidences,
        }
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{split_name}_transformer.csv"
    output[OUTPUT_COLUMNS].to_csv(output_path, index=False)

    print(f"Generated: {output_path}")
    print(f"Rows: {len(output)}")

    return output_path


def generate_sentiment_predictions() -> None:
    """Generate all four Phase 11 sentiment prediction files."""

    tokenizer, transformer, device = load_transformer()

    for split_name in ("validation", "test"):
        print(f"\nGenerating {split_name} predictions...")

        df = load_split(split_name)

        generate_traditional_predictions(df, split_name)

        generate_transformer_predictions(
            df=df,
            split_name=split_name,
            tokenizer=tokenizer,
            model=transformer,
            device=device,
        )

    print("\nSentiment prediction generation completed.")


if __name__ == "__main__":
    generate_sentiment_predictions()
