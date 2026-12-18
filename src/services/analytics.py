
"""Database aggregation services for customer feedback analytics."""

from datetime import date, datetime, time, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.database.models import (
    EmotionPrediction,
    Feedback,
    FeedbackTopic,
    SentimentPrediction,
    Topic,
)


class AnalyticsService:
    """Provides analytics queries over feedback and prediction tables."""

    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def _date_conditions(
        start_date: date | None,
        end_date: date | None,
    ) -> list[Any]:
        """Build inclusive calendar-date filters for Feedback.created_at."""

        conditions = []

        if start_date is not None:
            start_datetime = datetime.combine(
                start_date,
                time.min,
            )
            conditions.append(
                Feedback.created_at >= start_datetime
            )

        if end_date is not None:
            end_exclusive = datetime.combine(
                end_date + timedelta(days=1),
                time.min,
            )
            conditions.append(
                Feedback.created_at < end_exclusive
            )

        return conditions

    def overview(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        """Return overall feedback and prediction counts."""

        conditions = self._date_conditions(
            start_date,
            end_date,
        )

        feedback_statement = select(
            func.count(Feedback.id),
            func.avg(Feedback.rating),
        ).where(*conditions)

        feedback_row = self.db.execute(
            feedback_statement
        ).one()

        sentiment_statement = (
            select(func.count(SentimentPrediction.id))
            .join(
                Feedback,
                Feedback.id == SentimentPrediction.feedback_id,
            )
            .where(*conditions)
        )

        emotion_statement = (
            select(func.count(EmotionPrediction.id))
            .join(
                Feedback,
                Feedback.id == EmotionPrediction.feedback_id,
            )
            .where(*conditions)
        )

        topic_statement = (
            select(func.count(FeedbackTopic.id))
            .join(
                Feedback,
                Feedback.id == FeedbackTopic.feedback_id,
            )
            .where(*conditions)
        )

        average_rating = feedback_row[1]

        return {
            "total_feedback": int(feedback_row[0] or 0),
            "average_rating": (
                round(float(average_rating), 2)
                if average_rating is not None
                else None
            ),
            "sentiment_predictions": int(
                self.db.scalar(sentiment_statement) or 0
            ),
            "emotion_predictions": int(
                self.db.scalar(emotion_statement) or 0
            ),
            "topic_predictions": int(
                self.db.scalar(topic_statement) or 0
            ),
        }

    def sentiment_distribution(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        """Return sentiment label counts and average confidence."""

        statement = (
            select(
                SentimentPrediction.label,
                func.count(SentimentPrediction.id).label("count"),
                func.avg(
                    SentimentPrediction.confidence
                ).label("average_confidence"),
            )
            .join(
                Feedback,
                Feedback.id == SentimentPrediction.feedback_id,
            )
            .where(
                *self._date_conditions(start_date, end_date)
            )
            .group_by(SentimentPrediction.label)
            .order_by(func.count(SentimentPrediction.id).desc())
        )

        return self._distribution_result(statement)

    def emotion_distribution(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        """Return emotion label counts and average confidence."""

        statement = (
            select(
                EmotionPrediction.label,
                func.count(EmotionPrediction.id).label("count"),
                func.avg(
                    EmotionPrediction.confidence
                ).label("average_confidence"),
            )
            .join(
                Feedback,
                Feedback.id == EmotionPrediction.feedback_id,
            )
            .where(
                *self._date_conditions(start_date, end_date)
            )
            .group_by(EmotionPrediction.label)
            .order_by(func.count(EmotionPrediction.id).desc())
        )

        return self._distribution_result(statement)

    def topic_distribution(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        """Return topic counts and average prediction confidence."""

        statement = (
            select(
                Topic.name,
                func.count(FeedbackTopic.id).label("count"),
                func.avg(
                    FeedbackTopic.confidence
                ).label("average_confidence"),
            )
            .join(
                FeedbackTopic,
                FeedbackTopic.topic_id == Topic.id,
            )
            .join(
                Feedback,
                Feedback.id == FeedbackTopic.feedback_id,
            )
            .where(
                *self._date_conditions(start_date, end_date)
            )
            .group_by(Topic.name)
            .order_by(func.count(FeedbackTopic.id).desc())
        )

        return self._distribution_result(statement)

    def feedback_trends(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        """Return feedback volume grouped by calendar date."""

        day_expression = func.date(
            Feedback.created_at
        ).label("date")

        statement = (
            select(
                day_expression,
                func.count(Feedback.id).label("count"),
            )
            .where(
                *self._date_conditions(start_date, end_date)
            )
            .group_by(day_expression)
            .order_by(day_expression.asc())
        )

        rows = self.db.execute(statement).all()

        items = [
            {
                "date": row.date.isoformat()
                if hasattr(row.date, "isoformat")
                else str(row.date),
                "count": int(row.count),
            }
            for row in rows
        ]

        return {
            "total": sum(item["count"] for item in items),
            "items": items,
        }

    def _distribution_result(self, statement) -> dict[str, Any]:
        """Format a grouped label aggregation consistently."""

        rows = self.db.execute(statement).all()

        items = [
            {
                "label": str(row[0]),
                "count": int(row[1]),
                "average_confidence": (
                    round(float(row[2]), 4)
                    if row[2] is not None
                    else None
                ),
            }
            for row in rows
        ]

        return {
            "total": sum(item["count"] for item in items),
            "items": items,
        }
