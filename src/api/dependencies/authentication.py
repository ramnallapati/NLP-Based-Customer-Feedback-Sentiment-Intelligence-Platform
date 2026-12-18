
"""Authentication and role-based authorization dependencies."""

from collections.abc import Callable
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.api.dependencies.database import get_database_session
from src.core.security import decode_access_token
from src.database.models import User

bearer_scheme = HTTPBearer(auto_error=False)

ALLOWED_ROLES = {"admin", "analyst", "employee"}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(
        bearer_scheme
    ),
    db: Session = Depends(get_database_session),
) -> User:
    """Resolve the active user from a valid bearer token."""

    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credentials is None:
        raise unauthorized

    try:
        payload = decode_access_token(credentials.credentials)
        user_id = UUID(payload["sub"])
    except (jwt.InvalidTokenError, ValueError, KeyError, TypeError):
        raise unauthorized

    user = db.get(User, user_id)

    if user is None or not user.is_active:
        raise unauthorized

    return user


def require_roles(*allowed_roles: str) -> Callable:
    """Return a dependency that checks the user's role."""

    if not allowed_roles or not set(allowed_roles).issubset(ALLOWED_ROLES):
        raise ValueError("Invalid or missing allowed roles.")

    def role_checker(
        current_user: User = Depends(get_current_user),
    ) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this resource.",
            )
        return current_user

    return role_checker


def get_admin_user(
    current_user: User = Depends(require_roles("admin")),
) -> User:
    return current_user


def get_analyst_or_admin(
    current_user: User = Depends(
        require_roles("analyst", "admin")
    ),
) -> User:
    return current_user
