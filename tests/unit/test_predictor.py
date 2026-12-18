
import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.nlp.intelligence.predictor import IntelligencePredictor


def test_predictor_load_and_predict(tmp_path):
    texts = [
        "excellent product and amazing quality",
        "wonderful experience and very happy",
        "terrible product and very poor quality",
        "awful experience and very disappointed",
    ]
    labels = ["joy", "joy", "anger", "anger"]

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression()),
        ]
    )
    model.fit(texts, labels)

    joblib.dump(model, tmp_path / "emotion_classifier.joblib")

    predictor = IntelligencePredictor(tmp_path)
    predictor.load_models()

    result = predictor.predict("excellent product")

    assert result["predictions"]["emotion"]["label"] in {"joy", "anger"}
    assert 0.0 <= result["predictions"]["emotion"]["confidence"] <= 1.0


def test_empty_text_is_rejected(tmp_path):
    predictor = IntelligencePredictor(tmp_path)

    with pytest.raises(ValueError):
        predictor.predict("   ")


def test_missing_models_are_rejected(tmp_path):
    predictor = IntelligencePredictor(tmp_path)

    with pytest.raises(FileNotFoundError):
        predictor.load_models()
