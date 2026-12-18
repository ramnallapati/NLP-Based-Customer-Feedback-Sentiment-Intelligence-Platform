
"""Authentication business logic."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.core.security import hash_password, verify_password
from src.database.models import User


class AuthenticationService:
    """Register users and authenticate credentials."""

    def __init__(self, db: Session):
        self.db = db

    def get_user_by_email(self, email: str) -> User | None:
        statement = select(User).where(
            func.lower(User.email) == email.lower()
        )
        return self.db.scalar(statement)

    def register_user(
        self,
        email: str,
        password: str,
        full_name: str | None = None,
    ) -> User:
        existing_user = self.get_user_by_email(email)

        if existing_user:
            raise ValueError("An account with this email already exists.")

        user = User(
            email=email.lower(),
            full_name=full_name,
            hashed_password=hash_password(password),
            role="analyst",
            is_active=True,
        )

        try:
            self.db.add(user)
            self.db.commit()
            self.db.refresh(user)
            return user
        except Exception:
            self.db.rollback()
            raise

    def authenticate_user(
        self,
        email: str,
        password: str,
    ) -> User | None:
        user = self.get_user_by_email(email)

        if not user or not user.hashed_password:
            return None

        if not verify_password(password, user.hashed_password):
            return None

        if not user.is_active:
            return None

        return user
