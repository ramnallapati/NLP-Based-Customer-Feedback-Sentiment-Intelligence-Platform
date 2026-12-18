
"""Repository layer for feedback intelligence persistence."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from src.database.models import (
    Customer,
    EmotionPrediction,
    Feedback,
    FeedbackTopic,
    ModelRegistry,
    SentimentPrediction,
    Topic,
)


class FeedbackRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, **values: Any) -> Feedback:
        feedback = Feedback(**values)
        self.db.add(feedback)
        self.db.flush()
        return feedback

    def get_by_id(self, feedback_id: uuid.UUID) -> Feedback | None:
        statement = (
            select(Feedback)
            .where(Feedback.id == feedback_id)
            .options(
                selectinload(Feedback.sentiment_predictions),
                selectinload(Feedback.emotion_predictions),
                selectinload(Feedback.topic_links).selectinload(
                    FeedbackTopic.topic
                ),
            )
        )
        return self.db.scalar(statement)

    def get_by_external_id(
        self,
        external_feedback_id: str,
    ) -> Feedback | None:
        statement = select(Feedback).where(
            Feedback.external_feedback_id == external_feedback_id
        )
        return self.db.scalar(statement)

    def list_recent(self, limit: int = 50) -> list[Feedback]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")

        statement = (
            select(Feedback)
            .order_by(Feedback.created_at.desc())
            .limit(limit)
        )
        return list(self.db.scalars(statement).all())

    def list_paginated(
        self,
        limit: int = 20,
        offset: int = 0,
        rating: Any = None,
        source: str | None = None,
    ) -> tuple[list[Feedback], int]:
        """Return paginated feedback and total matching records."""

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")

        if offset < 0:
            raise ValueError("offset cannot be negative")

        filters = []

        if rating is not None:
            filters.append(Feedback.rating == rating)

        if source is not None:
            filters.append(Feedback.source == source)

        count_statement = (
            select(func.count())
            .select_from(Feedback)
            .where(*filters)
        )

        total = self.db.scalar(count_statement) or 0

        statement = (
            select(Feedback)
            .where(*filters)
            .order_by(Feedback.created_at.desc(), Feedback.id.desc())
            .offset(offset)
            .limit(limit)
        )

        items = list(self.db.scalars(statement).all())

        return items, total

    def update(
        self,
        feedback: Feedback,
        values: dict[str, Any],
    ) -> Feedback:
        """Update permitted feedback fields."""

        for field, value in values.items():
            if field == "metadata":
                field = "metadata_json"

            setattr(feedback, field, value)

        self.db.flush()

        return feedback

    def delete(self, feedback: Feedback) -> None:
        """Delete a feedback record."""

        self.db.delete(feedback)
        self.db.flush()


class CustomerRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_or_create(
        self,
        external_customer_id: str | None = None,
        name: str | None = None,
        email: str | None = None,
    ) -> Customer:
        if external_customer_id:
            statement = select(Customer).where(
                Customer.external_customer_id == external_customer_id
            )
            customer = self.db.scalar(statement)

            if customer:
                return customer

        customer = Customer(
            external_customer_id=external_customer_id,
            name=name,
            email=email,
        )
        self.db.add(customer)
        self.db.flush()
        return customer


class ModelRegistryRepository:
    def __init__(self, db: Session):
        self.db = db

    def get(
        self,
        model_name: str,
        model_version: str,
        task: str,
    ) -> ModelRegistry | None:
        statement = select(ModelRegistry).where(
            ModelRegistry.model_name == model_name,
            ModelRegistry.model_version == model_version,
            ModelRegistry.task == task,
        )
        return self.db.scalar(statement)

    def register(
        self,
        model_name: str,
        model_version: str,
        task: str,
        framework: str | None = None,
        artifact_path: str | None = None,
        metrics: dict | None = None,
        is_active: bool = False,
    ) -> ModelRegistry:
        existing = self.get(model_name, model_version, task)

        if existing:
            existing.framework = framework
            existing.artifact_path = artifact_path
            existing.metrics = metrics
            existing.is_active = is_active
            self.db.flush()
            return existing

        model = ModelRegistry(
            model_name=model_name,
            model_version=model_version,
            task=task,
            framework=framework,
            artifact_path=artifact_path,
            metrics=metrics,
            is_active=is_active,
        )
        self.db.add(model)
        self.db.flush()
        return model


class PredictionRepository:
    def __init__(self, db: Session):
        self.db = db

    def add_sentiment(
        self,
        feedback_id: uuid.UUID,
        label: str,
        confidence: float | None = None,
        model_id: uuid.UUID | None = None,
        probabilities: dict | None = None,
    ) -> SentimentPrediction:
        prediction = SentimentPrediction(
            feedback_id=feedback_id,
            label=label,
            confidence=confidence,
            model_id=model_id,
            probabilities=probabilities,
        )
        self.db.add(prediction)
        self.db.flush()
        return prediction

    def add_emotion(
        self,
        feedback_id: uuid.UUID,
        label: str,
        confidence: float | None = None,
        model_id: uuid.UUID | None = None,
        probabilities: dict | None = None,
    ) -> EmotionPrediction:
        prediction = EmotionPrediction(
            feedback_id=feedback_id,
            label=label,
            confidence=confidence,
            model_id=model_id,
            probabilities=probabilities,
        )
        self.db.add(prediction)
        self.db.flush()
        return prediction

    def add_topic(
        self,
        feedback_id: uuid.UUID,
        topic_name: str,
        confidence: float | None = None,
        model_id: uuid.UUID | None = None,
    ) -> FeedbackTopic:
        topic_statement = select(Topic).where(
            Topic.name == topic_name
        )
        topic = self.db.scalar(topic_statement)

        if topic is None:
            topic = Topic(name=topic_name)
            self.db.add(topic)
            self.db.flush()

        link = FeedbackTopic(
            feedback_id=feedback_id,
            topic_id=topic.id,
            confidence=confidence,
            model_id=model_id,
        )
        self.db.add(link)
        self.db.flush()
        return link
