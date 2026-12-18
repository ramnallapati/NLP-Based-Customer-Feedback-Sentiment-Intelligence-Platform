
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import load_npz

class Phase9DataLoader:
    """Load Phase 6 data and feature artifacts for Phase 9."""

    LABEL_CANDIDATES = [
        "sentiment_label",
        "sentiment",
        "label",
        "target",
    ]

    def __init__(self, project_root, config):
        self.project_root = Path(project_root)
        self.config = config["phase9"]

        self.data_dir = (
            self.project_root / self.config["input"]["data_dir"]
        )
        self.feature_dir = (
            self.project_root / self.config["input"]["feature_dir"]
        )

    def _load_csv(self, filename):
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return pd.read_csv(path)

    def _load_matrix(self, filename):
        path = self.feature_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Feature matrix not found: {path}")
        return load_npz(path)

    def _load_vectorizer(self):
        path = self.feature_dir / self.config["input"]["vectorizer_file"]
        if not path.exists():
            raise FileNotFoundError(f"TF-IDF vectorizer not found: {path}")
        return joblib.load(path)

    def _resolve_label_column(self, dataframe):
        configured = self.config["columns"].get("label", "auto")

        if configured != "auto":
            if configured not in dataframe.columns:
                raise ValueError(
                    f"Label column '{configured}' is missing."
                )
            return configured

        for column in self.LABEL_CANDIDATES:
            if column in dataframe.columns:
                return column

        raise ValueError(
            "Could not find sentiment label column. "
            f"Available columns: {list(dataframe.columns)}"
        )

    def load(self):
        input_config = self.config["input"]

        train_df = self._load_csv(input_config["train_file"])
        validation_df = self._load_csv(input_config["validation_file"])
        test_df = self._load_csv(input_config["test_file"])

        X_train = self._load_matrix(input_config["train_matrix"])
        X_validation = self._load_matrix(
            input_config["validation_matrix"]
        )
        X_test = self._load_matrix(input_config["test_matrix"])

        label_column = self._resolve_label_column(train_df)
        text_column = self.config["columns"]["text"]

        datasets = [
            ("train", train_df, X_train),
            ("validation", validation_df, X_validation),
            ("test", test_df, X_test),
        ]

        for name, dataframe, matrix in datasets:
            if label_column not in dataframe.columns:
                raise ValueError(
                    f"{name} CSV is missing label column {label_column}."
                )

            if text_column not in dataframe.columns:
                raise ValueError(
                    f"{name} CSV is missing text column {text_column}."
                )

            if len(dataframe) != matrix.shape[0]:
                raise ValueError(
                    f"{name} row mismatch: CSV={len(dataframe)}, "
                    f"matrix={matrix.shape[0]}."
                )

            if dataframe[label_column].isna().any():
                raise ValueError(f"{name} contains missing labels.")

        y_train = train_df[label_column].astype(str)
        y_validation = validation_df[label_column].astype(str)
        y_test = test_df[label_column].astype(str)

        train_classes = set(y_train.unique())

        if set(y_validation.unique()) - train_classes:
            raise ValueError("Validation contains unknown classes.")

        if set(y_test.unique()) - train_classes:
            raise ValueError("Test contains unknown classes.")

        vectorizer = self._load_vectorizer()

        if (
            X_train.shape[1] != len(vectorizer.get_feature_names_out())
        ):
            raise ValueError(
                "TF-IDF feature count does not match the saved vectorizer."
            )

        return {
            "train_df": train_df,
            "validation_df": validation_df,
            "test_df": test_df,
            "X_train": X_train,
            "X_validation": X_validation,
            "X_test": X_test,
            "y_train": y_train,
            "y_validation": y_validation,
            "y_test": y_test,
            "label_column": label_column,
            "text_column": text_column,
            "vectorizer": vectorizer,
        }