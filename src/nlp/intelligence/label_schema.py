
"""Central definitions and validation for Phase 10 labels."""

EMOTION_LABELS = {
    "joy",
    "anger",
    "sadness",
    "fear",
    "surprise",
    "disgust",
    "neutral",
}

TOPIC_LABELS = {
    "product_quality",
    "delivery",
    "pricing",
    "customer_support",
    "refund",
    "usability",
    "product_features",
    "other",
}


def normalize_label(value: object) -> str:
    """Normalize a label to lowercase snake_case."""
    if value is None:
        return ""

    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def validate_labels(
    values: list[str],
    allowed_labels: set[str],
    task_name: str,
) -> None:
    """Raise a useful error when labels are outside the approved schema."""
    invalid = sorted(
        {
            normalize_label(value)
            for value in values
            if normalize_label(value) and normalize_label(value) not in allowed_labels
        }
    )

    if invalid:
        raise ValueError(
            f"Invalid {task_name} labels: {invalid}. "
            f"Allowed labels: {sorted(allowed_labels)}"
        )
