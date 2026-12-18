
"""Pydantic schemas for analytics API responses."""

from pydantic import BaseModel, ConfigDict


class AnalyticsOverviewResponse(BaseModel):
    total_feedback: int
    average_rating: float | None
    sentiment_predictions: int
    emotion_predictions: int
    topic_predictions: int


class DistributionItem(BaseModel):
    label: str
    count: int
    average_confidence: float | None = None


class DistributionResponse(BaseModel):
    total: int
    items: list[DistributionItem]


class TrendItem(BaseModel):
    date: str
    count: int


class TrendsResponse(BaseModel):
    total: int
    items: list[TrendItem]
