
from unittest.mock import patch

from src.models.transformer.transformer_model import (
    TransformerModelFactory,
)

def test_transformer_model_factory_loads_model():
    with patch(
        "src.models.transformer.transformer_model."
        "AutoModelForSequenceClassification.from_pretrained"
    ) as mocked_loader:

        TransformerModelFactory.load_model(
            "bert-base-uncased",
            num_labels=3,
        )

        mocked_loader.assert_called_once_with(
            "bert-base-uncased",
            num_labels=3,
        )

def test_transformer_model_factory_loads_tokenizer():
    with patch(
        "src.models.transformer.transformer_model."
        "AutoTokenizer.from_pretrained"
    ) as mocked_loader:

        TransformerModelFactory.load_tokenizer(
            "bert-base-uncased"
        )

        mocked_loader.assert_called_once_with("bert-base-uncased")