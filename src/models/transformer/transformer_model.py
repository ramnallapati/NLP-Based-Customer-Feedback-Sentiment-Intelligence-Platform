
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


class TransformerModelFactory:
    """Load pretrained Transformer models for sentiment classification."""

    @staticmethod
    def load_tokenizer(model_name):
        return AutoTokenizer.from_pretrained(model_name)

    @staticmethod
    def load_model(model_name, num_labels):
        return AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        )
