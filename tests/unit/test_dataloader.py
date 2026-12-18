
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from src.optimization.data_loader import Phase9DataLoader

def test_phase9_data_loader(tmp_path):
    data_dir = tmp_path / "data"
    feature_dir = tmp_path / "features"

    data_dir.mkdir()
    feature_dir.mkdir()

    train = pd.DataFrame({
        "normalized_text": [
            "good product",
            "bad product",
            "excellent quality",
            "poor quality",
        ],
        "sentiment": [
            "positive",
            "negative",
            "positive",
            "negative",
        ],
    })

    validation = train.iloc[:2].copy()
    test = train.iloc[2:].copy()

    train.to_csv(data_dir / "train.csv", index=False)
    validation.to_csv(data_dir / "validation.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train["normalized_text"])
    X_validation = vectorizer.transform(validation["normalized_text"])
    X_test = vectorizer.transform(test["normalized_text"])

    save_npz(feature_dir / "train.npz", X_train)
    save_npz(feature_dir / "validation.npz", X_validation)
    save_npz(feature_dir / "test.npz", X_test)

    joblib.dump(vectorizer, feature_dir / "vectorizer.joblib")

    config = {
        "phase9": {
            "input": {
                "data_dir": "data",
                "feature_dir": "features",
                "train_file": "train.csv",
                "validation_file": "validation.csv",
                "test_file": "test.csv",
                "train_matrix": "train.npz",
                "validation_matrix": "validation.npz",
                "test_matrix": "test.npz",
                "vectorizer_file": "vectorizer.joblib",
            },
            "columns": {
                "text": "normalized_text",
                "label": "auto",
            },
        }
    }

    loader = Phase9DataLoader(tmp_path, config)
    result = loader.load()

    assert result["X_train"].shape[0] == 4
    assert result["X_validation"].shape[0] == 2
    assert result["X_test"].shape[0] == 2
    assert result["label_column"] == "sentiment"

def test_missing_data_file_raises_error(tmp_path):
    config = {
        "phase9": {
            "input": {
                "data_dir": "missing",
                "feature_dir": "features",
                "train_file": "train.csv",
                "validation_file": "validation.csv",
                "test_file": "test.csv",
                "train_matrix": "train.npz",
                "validation_matrix": "validation.npz",
                "test_matrix": "test.npz",
                "vectorizer_file": "vectorizer.joblib",
            },
            "columns": {
                "text": "normalized_text",
                "label": "auto",
            },
        }
    }

    loader = Phase9DataLoader(tmp_path, config)

    with pytest.raises(FileNotFoundError):
        loader.load()