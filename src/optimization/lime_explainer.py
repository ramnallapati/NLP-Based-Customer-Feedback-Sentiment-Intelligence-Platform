
from pathlib import Path

import numpy as np
from lime.lime_text import LimeTextExplainer

class LIMEExplainer:
    """Explain individual sentiment predictions using LIME."""

    def __init__(
        self,
        model,
        vectorizer,
        class_names,
        num_samples=1000,
        num_features=10,
        random_state=42,
    ):
        self.model = model
        self.vectorizer = vectorizer
        self.class_names = class_names
        self.num_samples = num_samples
        self.num_features = num_features
        self.random_state = random_state

        self.explainer = LimeTextExplainer(
            class_names=class_names,
            random_state=random_state,
        )

    def _predict_proba(self, texts):
        matrix = self.vectorizer.transform(texts)
        probabilities = self.model.predict_proba(matrix)

        return np.asarray(probabilities)

    def explain(
        self,
        text,
        output_path,
    ):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("LIME requires a non-empty review.")

        explanation = self.explainer.explain_instance(
            text_instance=text,
            classifier_fn=self._predict_proba,
            labels=list(range(len(self.class_names))),
            num_features=self.num_features,
            num_samples=self.num_samples,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        explanation.save_to_file(str(output_path))

        return {
            "review": text,
            "predicted_probabilities": self._predict_proba([text])[0].tolist(),
            "explanation": [
                {
                    "word": word,
                    "contribution": float(weight),
                }
                for word, weight in explanation.as_list(
                    label=explanation.top_labels[0]
                )
            ],
        }