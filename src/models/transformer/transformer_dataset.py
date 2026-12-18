
import torch
from torch.utils.data import Dataset


class SentimentDataset(Dataset):
    """PyTorch dataset for Transformer sentiment classification."""

    def __init__(
        self,
        texts,
        labels,
        tokenizer,
        max_length=256,
    ):
        if len(texts) != len(labels):
            raise ValueError("Texts and labels must have equal lengths.")

        self.texts = [
            "" if text is None else str(text)
            for text in texts
        ]
        self.labels = [int(label) for label in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoding = self.tokenizer(
            self.texts[index],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long,
            ),
        }

        return item
