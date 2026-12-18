
"""Pydantic schemas for feedback API operations."""

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class FeedbackBase(BaseModel):
    """Common feedback fields."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    review_text: str = Field(
        min_length=1,
        max_length=20000,
        description="Customer feedback or review text.",
    )

    rating: Decimal | None = Field(
        default=None,
        ge=1,
        le=5,
        max_digits=2,
        decimal_places=1,
        description="Customer rating from 1.0 to 5.0.",
    )

    source: str | None = Field(
        default=None,
        max_length=100,
    )

    language: str | None = Field(
        default=None,
        max_length=20,
    )

    metadata: dict[str, Any] | None = None

    @field_validator("review_text")
    @classmethod
    def validate_review_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Review text cannot be empty.")

        return value


class FeedbackCreate(FeedbackBase):
    """Schema for creating feedback."""

    external_feedback_id: str | None = Field(
        default=None,
        max_length=150,
    )

    customer_id: UUID | None = None

    external_customer_id: str | None = Field(
        default=None,
        max_length=150,
    )

    customer_name: str | None = Field(
        default=None,
        max_length=200,
    )

    customer_email: str | None = Field(
        default=None,
        max_length=255,
    )

    @model_validator(mode="after")
    def validate_customer_reference(self):
        if self.customer_id and self.external_customer_id:
            raise ValueError(
                "Provide customer_id or external_customer_id, not both."
            )

        return self


class FeedbackUpdate(BaseModel):
    """Schema for partial feedback updates."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    review_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=20000,
    )

    external_feedback_id: str | None = Field(
        default=None,
        max_length=150,
    )

    rating: Decimal | None = Field(
        default=None,
        ge=1,
        le=5,
        max_digits=2,
        decimal_places=1,
    )

    source: str | None = Field(
        default=None,
        max_length=100,
    )

    language: str | None = Field(
        default=None,
        max_length=20,
    )

    metadata: dict[str, Any] | None = None

    @field_validator("review_text")
    @classmethod
    def validate_review_text(cls, value: str | None):
        if value is None:
            raise ValueError("Review text cannot be null.")

        value = value.strip()

        if not value:
            raise ValueError("Review text cannot be empty.")

        return value

    @model_validator(mode="after")
    def validate_update_fields(self):
        if not self.model_fields_set:
            raise ValueError(
                "At least one field must be provided for an update."
            )

        return self


class FeedbackResponse(BaseModel):
    """Schema returned for an individual feedback record."""

    model_config = ConfigDict(
        from_attributes=True,
        extra="forbid",
    )

    id: UUID
    customer_id: UUID | None
    external_feedback_id: str | None
    review_text: str
    normalized_text: str | None
    rating: Decimal | None
    source: str | None
    language: str | None
    metadata_json: dict[str, Any] | None = Field(
        validation_alias="metadata_json"
    )
    created_at: datetime
    updated_at: datetime


class FeedbackListResponse(BaseModel):
    """Paginated feedback response."""

    model_config = ConfigDict(extra="forbid")

    items: list[FeedbackResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    has_more: bool
