
"""Reusable components for the Streamlit analytics dashboard."""

from typing import Any

import pandas as pd
import streamlit as st


def render_metric_cards(overview: dict[str, Any]) -> None:
    """Display overview metrics."""

    columns = st.columns(5)

    metrics = [
        ("Total Feedback", overview.get("total_feedback", 0)),
        ("Average Rating", overview.get("average_rating")),
        (
            "Sentiment Predictions",
            overview.get("sentiment_predictions", 0),
        ),
        (
            "Emotion Predictions",
            overview.get("emotion_predictions", 0),
        ),
        (
            "Topic Predictions",
            overview.get("topic_predictions", 0),
        ),
    ]

    for column, (label, value) in zip(columns, metrics):
        display_value = (
            f"{value:.2f}"
            if isinstance(value, (float, int))
            and value is not None
            and label == "Average Rating"
            else str(value if value is not None else "N/A")
        )

        column.metric(label, display_value)


def render_distribution(
    title: str,
    result: dict[str, Any],
) -> None:
    """Display a label distribution as a bar chart and table."""

    st.subheader(title)

    items = result.get("items", [])

    if not items:
        st.info("No prediction data is available for this period.")
        return

    dataframe = pd.DataFrame(items)

    if not {"label", "count"}.issubset(dataframe.columns):
        st.warning("The API returned an unexpected distribution format.")
        return

    dataframe["count"] = pd.to_numeric(
        dataframe["count"],
        errors="coerce",
    ).fillna(0)

    st.bar_chart(
        dataframe.set_index("label")[["count"]]
    )

    display_columns = [
        column
        for column in [
            "label",
            "count",
            "average_confidence",
        ]
        if column in dataframe.columns
    ]

    st.dataframe(
        dataframe[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Total predictions: {result.get('total', len(items))}"
    )


def render_feedback_trends(
    result: dict[str, Any],
) -> None:
    """Display daily feedback volume."""

    st.subheader("Daily Feedback Trends")

    items = result.get("items", [])

    if not items:
        st.info("No feedback trend data is available.")
        return

    dataframe = pd.DataFrame(items)

    if not {"date", "count"}.issubset(dataframe.columns):
        st.warning("The API returned an unexpected trends format.")
        return

    dataframe["date"] = pd.to_datetime(
        dataframe["date"],
        errors="coerce",
    )

    dataframe["count"] = pd.to_numeric(
        dataframe["count"],
        errors="coerce",
    ).fillna(0)

    dataframe = dataframe.dropna(subset=["date"])
    dataframe = dataframe.sort_values("date")

    if dataframe.empty:
        st.info("No valid trend dates were returned.")
        return

    chart_data = dataframe.set_index("date")[["count"]]

    st.line_chart(chart_data)

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Total feedback in trend data: {result.get('total', 0)}"
    )
