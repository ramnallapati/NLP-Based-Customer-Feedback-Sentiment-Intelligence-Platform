
"""Request and response schemas for NLP inference."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


InferenceTask = Literal["sentiment", "emotion", "topic", "aspect"]


class InferenceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    feedback_id: UUID | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Text cannot be empty.")
        return value


class InferenceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    task: InferenceTask
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model_name: str
    model_version: str
    feedback_id: UUID | None = None
    sentiment_label: str | None = None


class BatchInferenceRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=50)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned = [text.strip() for text in values]
        if any(not text for text in cleaned):
            raise ValueError("Batch texts cannot contain empty values.")
        if any(len(text) > 20000 for text in cleaned):
            raise ValueError("Each text must be at most 20000 characters.")
        return cleaned
