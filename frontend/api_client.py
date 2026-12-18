
"""HTTP client for the Customer Feedback Intelligence API."""

import os
from datetime import date
from typing import Any

import requests


class APIClientError(Exception):
    """Raised when the backend API request fails."""


class APIClient:
    """Communicate with the FastAPI backend."""

    def __init__(self, base_url: str | None = None):
        self.base_url = (
            base_url
            or os.getenv(
                "FRONTEND_API_URL",
                "http://127.0.0.1:8000/api/v1",
            )
        ).rstrip("/")

        self.session = requests.Session()
        self.access_token: str | None = None

    def set_token(self, token: str | None) -> None:
        """Set or clear the JWT access token."""

        self.access_token = token

    def _headers(self) -> dict[str, str]:
        """Build request headers."""

        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

        if self.access_token:
            headers["Authorization"] = (
                f"Bearer {self.access_token}"
            )

        return headers

    def _request(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        """Execute an HTTP request and handle API errors."""

        url = f"{self.base_url}/{endpoint.lstrip('/')}"

        try:
            response = self.session.request(
                method=method,
                url=url,
                headers=self._headers(),
                params=params,
                json=json,
                timeout=30,
            )

        except requests.exceptions.ConnectionError as exc:
            raise APIClientError(
                "Cannot connect to FastAPI. "
                "Make sure the backend is running on "
                f"{self.base_url}."
            ) from exc

        except requests.exceptions.Timeout as exc:
            raise APIClientError(
                "The backend request timed out."
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise APIClientError(
                f"API request failed: {exc}"
            ) from exc

        if response.status_code == 401:
            raise APIClientError(
                "Authentication failed or your session expired. "
                "Please log in again."
            )

        if response.status_code == 403:
            raise APIClientError(
                "You do not have permission to access this resource."
            )

        if not response.ok:
            try:
                detail = response.json().get(
                    "detail",
                    response.text,
                )
            except ValueError:
                detail = response.text

            raise APIClientError(
                f"API error {response.status_code}: {detail}"
            )

        if response.status_code == 204 or not response.content:
            return None

        try:
            return response.json()
        except ValueError as exc:
            raise APIClientError(
                "The backend returned an invalid JSON response."
            ) from exc

    def login(
        self,
        email: str,
        password: str,
    ) -> dict[str, Any]:
        """Authenticate a user and return the login response."""

        result = self._request(
            "POST",
            "/auth/login",
            json={
                "email": email,
                "password": password,
            },
        )

        if not isinstance(result, dict):
            raise APIClientError(
                "Unexpected login response from the backend."
            )

        # Support the common direct and nested token response shapes.
        token = result.get("access_token")

        if not token and isinstance(result.get("token"), dict):
            token = result["token"].get("access_token")

        if not token:
            raise APIClientError(
                "The login response did not contain an access token. "
                "Check the backend LoginResponse schema."
            )

        self.set_token(token)

        return result

    def get_current_user(self) -> dict[str, Any]:
        """Return the authenticated user's profile."""

        return self._request("GET", "/auth/me")

    @staticmethod
    def _date_params(
        start_date: date | None,
        end_date: date | None,
    ) -> dict[str, str]:
        """Convert date filters to API query parameters."""

        params = {}

        if start_date:
            params["start_date"] = start_date.isoformat()

        if end_date:
            params["end_date"] = end_date.isoformat()

        return params

    def get_overview(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/analytics/overview",
            params=self._date_params(start_date, end_date),
        )

    def get_sentiment(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/analytics/sentiment",
            params=self._date_params(start_date, end_date),
        )

    def get_emotions(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/analytics/emotions",
            params=self._date_params(start_date, end_date),
        )

    def get_topics(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/analytics/topics",
            params=self._date_params(start_date, end_date),
        )

    def get_trends(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/analytics/trends",
            params=self._date_params(start_date, end_date),
        )
