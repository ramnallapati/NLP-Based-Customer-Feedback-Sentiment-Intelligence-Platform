
"""NLP Customer Feedback & Sentiment Intelligence Platform."""

from datetime import date, timedelta

import streamlit as st

from api_client import APIClient, APIClientError
from components import (
    render_distribution,
    render_feedback_trends,
    render_metric_cards,
)


st.set_page_config(
    page_title="Customer Feedback Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

if "access_token" not in st.session_state:
    st.session_state.access_token = None

if "user" not in st.session_state:
    st.session_state.user = None

if "api_client" not in st.session_state:
    st.session_state.api_client = APIClient()


def logout() -> None:
    """Clear the authenticated session."""

    st.session_state.access_token = None
    st.session_state.user = None
    st.session_state.api_client.set_token(None)
    st.rerun()


def show_login() -> None:
    """Render the login page."""

    st.title("📊 Customer Feedback Intelligence")
    st.subheader("Sign in to your analytics dashboard")

    st.write(
        "Analyze customer sentiment, emotions, topics, "
        "and feedback trends."
    )

    with st.form("login_form"):
        email = st.text_input(
            "Email address",
            placeholder="analyst@example.com",
        )

        password = st.text_input(
            "Password",
            type="password",
        )

        submitted = st.form_submit_button(
            "Sign in",
            use_container_width=True,
        )

    if submitted:
        if not email.strip() or not password:
            st.error("Enter both email and password.")
            return

        try:
            client = APIClient()
            result = client.login(
                email=email.strip(),
                password=password,
            )

            st.session_state.access_token = (
                result.get("access_token")
                or result.get("token", {}).get("access_token")
            )

            client.set_token(st.session_state.access_token)

            st.session_state.api_client = client

            try:
                st.session_state.user = client.get_current_user()
            except APIClientError:
                # Authentication succeeded; profile can be retried
                # on the next authenticated page load.
                st.session_state.user = result.get("user", {})

            st.success("Login successful.")
            st.rerun()

        except APIClientError as exc:
            st.error(str(exc))


def show_sidebar(client: APIClient) -> tuple[date, date]:
    """Render dashboard navigation and date filters."""

    st.sidebar.title("Customer Intelligence")

    user = st.session_state.user or {}

    st.sidebar.write(
        f"**User:** {user.get('full_name') or user.get('email', 'Analyst')}"
    )

    st.sidebar.write(
        f"**Role:** {user.get('role', 'analyst')}"
    )

    st.sidebar.divider()

    today = date.today()
    default_start = today - timedelta(days=30)

    st.sidebar.subheader("Date Filters")

    start_date = st.sidebar.date_input(
        "Start date",
        value=default_start,
        max_value=today,
        key="analytics_start_date",
    )

    end_date = st.sidebar.date_input(
        "End date",
        value=today,
        max_value=today,
        key="analytics_end_date",
    )

    if start_date > end_date:
        st.sidebar.error(
            "Start date cannot be later than end date."
        )

    st.sidebar.divider()

    if st.sidebar.button(
        "🔄 Refresh Dashboard",
        use_container_width=True,
    ):
        st.rerun()

    if st.sidebar.button(
        "🚪 Logout",
        use_container_width=True,
    ):
        logout()

    return start_date, end_date


def show_dashboard() -> None:
    """Render the complete analytics dashboard."""

    client = st.session_state.api_client

    client.set_token(st.session_state.access_token)

    st.title("Customer Feedback Intelligence Dashboard")

    st.caption(
        "NLP-powered sentiment, emotion, topic, and feedback analytics."
    )

    start_date, end_date = show_sidebar(client)

    if start_date > end_date:
        st.warning("Correct the date range to continue.")
        return

    st.caption(
        f"Showing data from {start_date.isoformat()} "
        f"to {end_date.isoformat()}."
    )

    with st.spinner("Loading analytics from FastAPI..."):
        try:
            overview = client.get_overview(
                start_date,
                end_date,
            )

            sentiment = client.get_sentiment(
                start_date,
                end_date,
            )

            emotions = client.get_emotions(
                start_date,
                end_date,
            )

            topics = client.get_topics(
                start_date,
                end_date,
            )

            trends = client.get_trends(
                start_date,
                end_date,
            )

        except APIClientError as exc:
            if "session expired" in str(exc).lower():
                st.error(str(exc))
                st.session_state.access_token = None
                st.session_state.user = None
                st.session_state.api_client.set_token(None)
                st.rerun()
                return

            st.error(str(exc))
            st.info(
                "Check that the FastAPI backend is running "
                "and that the analytics endpoints are registered."
            )
            return

    # Overview metrics
    st.header("Business Overview")
    render_metric_cards(overview)

    st.divider()

    # Analytics sections
    sentiment_tab, emotion_tab, topic_tab, trend_tab = st.tabs(
        [
            "😊 Sentiment",
            "💬 Emotions",
            "🏷️ Topics",
            "📈 Trends",
        ]
    )

    with sentiment_tab:
        render_distribution(
            "Customer Sentiment Distribution",
            sentiment,
        )

    with emotion_tab:
        render_distribution(
            "Customer Emotion Distribution",
            emotions,
        )

    with topic_tab:
        render_distribution(
            "Customer Feedback Topic Distribution",
            topics,
        )

    with trend_tab:
        render_feedback_trends(trends)

    st.divider()

    st.caption(
        "NLP Customer Feedback & Sentiment Intelligence Platform"
    )


# ---------------------------------------------------------
# APPLICATION ENTRY POINT
# ---------------------------------------------------------

if not st.session_state.access_token:
    show_login()
else:
    show_dashboard()
