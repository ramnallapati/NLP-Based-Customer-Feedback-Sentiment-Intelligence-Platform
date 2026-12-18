
import torch

from src.models.transformer.transformer_dataset import SentimentDataset

class DummyTokenizer:
    def __call__(
        self,
        text,
        max_length,
        truncation,
        padding,
        return_attention_mask,
        return_tensors,
    ):
        return {
            "input_ids": torch.tensor([[101, 200, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

def test_sentiment_dataset_returns_tensors():
    dataset = SentimentDataset(
        texts=["This product is excellent"],
        labels=[2],
        tokenizer=DummyTokenizer(),
        max_length=32,
    )

    item = dataset[0]

    assert len(dataset) == 1
    assert isinstance(item["input_ids"], torch.Tensor)
    assert isinstance(item["attention_mask"], torch.Tensor)
    assert isinstance(item["labels"], torch.Tensor)
    assert item["labels"].item() == 2

def test_sentiment_dataset_rejects_mismatched_lengths():
    try:
        SentimentDataset(
            texts=["Good product"],
            labels=[],
            tokenizer=DummyTokenizer(),
        )
        assert False, "Expected ValueError"
    except ValueError:
        assert True