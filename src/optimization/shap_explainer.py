
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

class SHAPExplainer:
    """Explain a fitted linear sentiment classifier using SHAP."""

    def __init__(
        self,
        model,
        vectorizer,
        background_samples=50,
        explain_samples=30,
        max_display=15,
        random_state=42,
    ):
        self.model = model
        self.vectorizer = vectorizer
        self.background_samples = background_samples
        self.explain_samples = explain_samples
        self.max_display = max_display
        self.random_state = random_state

    def explain(
        self,
        X_train,
        X_test,
        output_dir,
    ):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(self.random_state)

        background_count = min(
            self.background_samples,
            X_train.shape[0],
        )
        explain_count = min(
            self.explain_samples,
            X_test.shape[0],
        )

        if background_count == 0 or explain_count == 0:
            raise ValueError("SHAP requires non-empty feature matrices.")

        background_indices = rng.choice(
            X_train.shape[0],
            size=background_count,
            replace=False,
        )

        explain_indices = rng.choice(
            X_test.shape[0],
            size=explain_count,
            replace=False,
        )

        background = X_train[background_indices].toarray()
        explain_data = X_test[explain_indices].toarray()

        feature_names = self.vectorizer.get_feature_names_out()

        explainer = shap.LinearExplainer(
            self.model,
            background,
            feature_perturbation="interventional",
        )

        shap_values = explainer(explain_data)

        # Use the mean absolute SHAP value across classes
        # for multiclass classifiers.
        values = shap_values.values

        if values.ndim == 3:
            importance = np.abs(values).mean(axis=(0, 2))
        else:
            importance = np.abs(values).mean(axis=0)

        top_indices = np.argsort(importance)[-self.max_display:][::-1]

        import pandas as pd

        pd.DataFrame({
            "feature": feature_names[top_indices],
            "mean_absolute_shap": importance[top_indices],
        }).to_csv(
            output_dir / "shap_feature_importance.csv",
            index=False,
        )

        plt.figure(figsize=(10, 7))
        plt.barh(
            feature_names[top_indices][::-1],
            importance[top_indices][::-1],
        )
        plt.xlabel("Mean absolute SHAP value")
        plt.title("SHAP Feature Importance")
        plt.tight_layout()
        plt.savefig(
            output_dir / "shap_feature_importance.png",
            dpi=150,
        )
        plt.close()

        return {
            "explained_samples": int(explain_count),
            "background_samples": int(background_count),
            "top_features": feature_names[top_indices].tolist(),
        }