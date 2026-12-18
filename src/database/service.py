
"""Transactional persistence services."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from src.database.repositories import (
    CustomerRepository,
    FeedbackRepository,
    ModelRegistryRepository,
    PredictionRepository,
)


class FeedbackPersistenceService:
    """Persist feedback and its NLP analysis atomically."""

    def __init__(self, db: Session):
        self.db = db
        self.feedback_repository = FeedbackRepository(db)
        self.customer_repository = CustomerRepository(db)
        self.model_repository = ModelRegistryRepository(db)
        self.prediction_repository = PredictionRepository(db)

    def save_feedback_analysis(
        self,
        feedback_data: dict[str, Any],
        analysis_data: dict[str, Any] | None = None,
    ):
        analysis_data = analysis_data or {}

        try:
            customer_id = feedback_data.get("customer_id")

            if not customer_id and feedback_data.get(
                "external_customer_id"
            ):
                customer = self.customer_repository.get_or_create(
                    external_customer_id=feedback_data.get(
                        "external_customer_id"
                    ),
                    name=feedback_data.get("customer_name"),
                    email=feedback_data.get("customer_email"),
                )
                customer_id = customer.id

            feedback = self.feedback_repository.create(
                customer_id=customer_id,
                external_feedback_id=feedback_data.get(
                    "external_feedback_id"
                ),
                review_text=feedback_data["review_text"],
                normalized_text=feedback_data.get("normalized_text"),
                rating=feedback_data.get("rating"),
                source=feedback_data.get("source"),
                language=feedback_data.get("language"),
                metadata_json=feedback_data.get("metadata"),
            )

            sentiment = analysis_data.get("sentiment")
            if sentiment:
                model_id = self._get_model_id(
                    sentiment.get("model")
                )
                self.prediction_repository.add_sentiment(
                    feedback_id=feedback.id,
                    label=sentiment["label"],
                    confidence=sentiment.get("confidence"),
                    model_id=model_id,
                    probabilities=sentiment.get("probabilities"),
                )

            emotion = analysis_data.get("emotion")
            if emotion:
                model_id = self._get_model_id(
                    emotion.get("model")
                )
                self.prediction_repository.add_emotion(
                    feedback_id=feedback.id,
                    label=emotion["label"],
                    confidence=emotion.get("confidence"),
                    model_id=model_id,
                    probabilities=emotion.get("probabilities"),
                )

            for topic_data in analysis_data.get("topics", []):
                model_id = self._get_model_id(
                    topic_data.get("model")
                )
                self.prediction_repository.add_topic(
                    feedback_id=feedback.id,
                    topic_name=topic_data["label"],
                    confidence=topic_data.get("confidence"),
                    model_id=model_id,
                )

            self.db.commit()
            self.db.refresh(feedback)
            return feedback

        except Exception:
            self.db.rollback()
            raise

    def _get_model_id(self, model_data: dict | None):
        if not model_data:
            return None

        model = self.model_repository.register(
            model_name=model_data["name"],
            model_version=model_data["version"],
            task=model_data["task"],
            framework=model_data.get("framework"),
            artifact_path=model_data.get("artifact_path"),
            metrics=model_data.get("metrics"),
            is_active=model_data.get("is_active", False),
        )
        return model.id
