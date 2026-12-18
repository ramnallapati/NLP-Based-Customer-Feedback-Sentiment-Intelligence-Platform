
"""NLP inference API endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.dependencies.authentication import require_roles
from src.api.dependencies.database import get_database_session
from src.database.models import (
    AspectPrediction,
    EmotionPrediction,
    Feedback,
    FeedbackTopic,
    SentimentPrediction,
    Topic,
    User,
)
from src.schemas.inference import (
    InferenceRequest,
    InferenceResponse,
)
from src.services.model_inference import (
    ModelInferenceError,
    ModelInferenceService,
    ModelUnavailableError,
)

router = APIRouter(prefix="/inference", tags=["NLP Inference"])

inference_access = require_roles("analyst", "admin")


@router.post(
    "/{task}",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
)
def run_inference(
    task: str,
    payload: InferenceRequest,
    db: Session = Depends(get_database_session),
    current_user: User = Depends(inference_access),
):
    if task not in {"sentiment", "emotion", "topic", "aspect"}:
        raise HTTPException(
            status_code=422,
            detail="Supported tasks: sentiment, emotion, topic, aspect.",
        )

    if payload.feedback_id is not None:
        feedback = db.get(Feedback, payload.feedback_id)

        if feedback is None:
            raise HTTPException(
                status_code=404,
                detail="Feedback record not found.",
            )

    service = ModelInferenceService(db)

    try:
        result = service.predict(task, payload.text)

        sentiment_label = None

        # Aspect prediction uses a registered aspect classifier.
        # Its sentiment is determined by the actual sentiment model.
        if task == "aspect":
            sentiment_result = service.predict(
                "sentiment",
                payload.text,
            )
            sentiment_label = sentiment_result["label"]

        if payload.feedback_id is not None:
            _persist_prediction(
                db=db,
                task=task,
                feedback_id=payload.feedback_id,
                result=result,
                sentiment_label=sentiment_label,
            )

        return InferenceResponse(
            task=task,
            label=result["label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            model_name=result["model_name"],
            model_version=result["model_version"],
            feedback_id=payload.feedback_id,
            sentiment_label=sentiment_label,
        )

    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except ModelInferenceError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc


def _persist_prediction(
    db: Session,
    task: str,
    feedback_id,
    result: dict,
    sentiment_label: str | None,
) -> None:
    """Persist an actual model prediction."""

    model_id = result["model_id"]

    try:
        if task == "sentiment":
            db.add(
                SentimentPrediction(
                    feedback_id=feedback_id,
                    model_id=model_id,
                    label=result["label"],
                    confidence=result["confidence"],
                    probabilities=result["probabilities"],
                )
            )

        elif task == "emotion":
            db.add(
                EmotionPrediction(
                    feedback_id=feedback_id,
                    model_id=model_id,
                    label=result["label"],
                    confidence=result["confidence"],
                    probabilities=result["probabilities"],
                )
            )

        elif task == "aspect":
            db.add(
                AspectPrediction(
                    feedback_id=feedback_id,
                    model_id=model_id,
                    aspect=result["label"],
                    sentiment_label=sentiment_label,
                    confidence=result["confidence"],
                )
            )

        elif task == "topic":
            topic_statement = select(Topic).where(
                Topic.name == result["label"]
            )
            topic = db.scalars(topic_statement).first()

            if topic is None:
                topic = Topic(name=result["label"])
                db.add(topic)
                db.flush()

            db.add(
                FeedbackTopic(
                    feedback_id=feedback_id,
                    topic_id=topic.id,
                    confidence=result["confidence"],
                    model_id=model_id,
                )
            )

        db.commit()

    except Exception:
        db.rollback()
        raise
