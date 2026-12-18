
"""SQLAlchemy models for customer feedback intelligence."""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from src.database.session import Base


JSON_TYPE = JSON().with_variant(JSONB, "postgresql")


class TimestampMixin:
    """Common UTC timestamp columns."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class User(TimestampMixin, Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    full_name: Mapped[str | None] = mapped_column(String(150))
    hashed_password: Mapped[str | None] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(
        String(50),
        default="analyst",
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )


class Customer(TimestampMixin, Base):
    __tablename__ = "customers"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    external_customer_id: Mapped[str | None] = mapped_column(
        String(150),
        unique=True,
        index=True,
    )
    name: Mapped[str | None] = mapped_column(String(200))
    email: Mapped[str | None] = mapped_column(String(255))
    metadata_json: Mapped[dict | None] = mapped_column(
        "metadata",
        JSON_TYPE,
    )

    feedback_entries: Mapped[list["Feedback"]] = relationship(
        back_populates="customer"
    )


class ModelRegistry(TimestampMixin, Base):
    __tablename__ = "model_registry"
    __table_args__ = (
        UniqueConstraint(
            "model_name",
            "model_version",
            "task",
            name="uq_model_registry_name_version_task",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    model_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        index=True,
    )
    model_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    task: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
    )
    framework: Mapped[str | None] = mapped_column(String(100))
    artifact_path: Mapped[str | None] = mapped_column(Text)
    metrics: Mapped[dict | None] = mapped_column(JSON_TYPE)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )


class Feedback(TimestampMixin, Base):
    __tablename__ = "feedback"
    __table_args__ = (
        Index("ix_feedback_created_at", "created_at"),
        Index("ix_feedback_rating", "rating"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    customer_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("customers.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    external_feedback_id: Mapped[str | None] = mapped_column(
        String(150),
        unique=True,
        index=True,
    )
    review_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str | None] = mapped_column(Text)
    rating: Mapped[Decimal | None] = mapped_column(Numeric(2, 1))
    source: Mapped[str | None] = mapped_column(String(100))
    language: Mapped[str | None] = mapped_column(String(20))
    metadata_json: Mapped[dict | None] = mapped_column(
        "metadata",
        JSON_TYPE,
    )

    customer: Mapped["Customer | None"] = relationship(
        back_populates="feedback_entries"
    )
    sentiment_predictions: Mapped[list["SentimentPrediction"]] = relationship(
        back_populates="feedback",
        cascade="all, delete-orphan",
    )
    emotion_predictions: Mapped[list["EmotionPrediction"]] = relationship(
        back_populates="feedback",
        cascade="all, delete-orphan",
    )
    aspect_predictions: Mapped[list["AspectPrediction"]] = relationship(
        back_populates="feedback",
        cascade="all, delete-orphan",
    )
    topic_links: Mapped[list["FeedbackTopic"]] = relationship(
        back_populates="feedback",
        cascade="all, delete-orphan",
    )


class SentimentPrediction(TimestampMixin, Base):
    __tablename__ = "sentiment_predictions"
    __table_args__ = (
        Index(
            "ix_sentiment_feedback_created",
            "feedback_id",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    feedback_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("feedback.id", ondelete="CASCADE"),
        nullable=False,
    )
    model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_registry.id", ondelete="SET NULL"),
    )
    label: Mapped[str] = mapped_column(String(50), nullable=False)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(8, 7))
    probabilities: Mapped[dict | None] = mapped_column(JSON_TYPE)

    feedback: Mapped["Feedback"] = relationship(
        back_populates="sentiment_predictions"
    )


class EmotionPrediction(TimestampMixin, Base):
    __tablename__ = "emotion_predictions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    feedback_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("feedback.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_registry.id", ondelete="SET NULL"),
    )
    label: Mapped[str] = mapped_column(String(50), nullable=False)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(8, 7))
    probabilities: Mapped[dict | None] = mapped_column(JSON_TYPE)

    feedback: Mapped["Feedback"] = relationship(
        back_populates="emotion_predictions"
    )


class AspectPrediction(TimestampMixin, Base):
    __tablename__ = "aspect_predictions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    feedback_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("feedback.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_registry.id", ondelete="SET NULL"),
    )
    aspect: Mapped[str] = mapped_column(String(100), nullable=False)
    sentiment_label: Mapped[str | None] = mapped_column(String(50))
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(8, 7))
    start_offset: Mapped[int | None] = mapped_column(Integer)
    end_offset: Mapped[int | None] = mapped_column(Integer)

    feedback: Mapped["Feedback"] = relationship(
        back_populates="aspect_predictions"
    )


class Topic(TimestampMixin, Base):
    __tablename__ = "topics"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        nullable=False,
        index=True,
    )
    description: Mapped[str | None] = mapped_column(Text)

    feedback_links: Mapped[list["FeedbackTopic"]] = relationship(
        back_populates="topic"
    )


class FeedbackTopic(TimestampMixin, Base):
    __tablename__ = "feedback_topics"
    __table_args__ = (
        UniqueConstraint(
            "feedback_id",
            "topic_id",
            name="uq_feedback_topic",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    feedback_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("feedback.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    topic_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("topics.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(8, 7))
    model_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_registry.id", ondelete="SET NULL"),
    )

    feedback: Mapped["Feedback"] = relationship(
        back_populates="topic_links"
    )
    topic: Mapped["Topic"] = relationship(
        back_populates="feedback_links"
    )
