
from typing import Any


class ApplicationException(Exception):
    """Base exception for application-specific errors."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        error_code: str = "APPLICATION_ERROR",
        details: Any = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details

        super().__init__(message)


class DatabaseException(ApplicationException):
    """Database operation failure."""

    def __init__(self, message: str = "Database operation failed") -> None:
        super().__init__(
            message=message,
            status_code=503,
            error_code="DATABASE_ERROR",
        )


class DataValidationException(ApplicationException):
    """Invalid input data."""

    def __init__(
        self,
        message: str = "Invalid input data",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=422,
            error_code="DATA_VALIDATION_ERROR",
            details=details,
        )


class ModelInferenceException(ApplicationException):
    """Machine learning inference failure."""

    def __init__(
        self,
        message: str = "Model inference failed",
    ) -> None:
        super().__init__(
            message=message,
            status_code=500,
            error_code="MODEL_INFERENCE_ERROR",
        )


class ResourceNotFoundException(ApplicationException):
    """Requested resource does not exist."""

    def __init__(
        self,
        message: str = "Resource not found",
    ) -> None:
        super().__init__(
            message=message,
            status_code=404,
            error_code="RESOURCE_NOT_FOUND",
        )


class AuthenticationException(ApplicationException):
    """Authentication failure."""

    def __init__(
        self,
        message: str = "Authentication required",
    ) -> None:
        super().__init__(
            message=message,
            status_code=401,
            error_code="AUTHENTICATION_ERROR",
        )


class AuthorizationException(ApplicationException):
    """Authorization failure."""

    def __init__(
        self,
        message: str = "Permission denied",
    ) -> None:
        super().__init__(
            message=message,
            status_code=403,
            error_code="AUTHORIZATION_ERROR",
        )
