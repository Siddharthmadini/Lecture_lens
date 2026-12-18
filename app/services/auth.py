"""Password hashing and revocable token session management for LectureLens."""

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import bcrypt

from app.config import get_settings
from app.db import (
    create_session,
    create_user,
    get_session_with_user,
    get_user_by_email,
    revoke_session,
)


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt with a random salt."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, hashed_password: str | None) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not password or not hashed_password:
        return False
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            hashed_password.encode("utf-8"),
        )
    except ValueError:
        return False


def hash_token(raw_token: str) -> str:
    """Derive a SHA-256 digest of an opaque bearer session token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def sanitize_user(user: dict[str, Any]) -> dict[str, Any]:
    """Return a public user representation without password hashes."""
    return {
        "id": user["id"],
        "email": user["email"],
        "name": user["name"],
        "default_language": user.get("default_language", ""),
        "theme": user.get("theme", "dark"),
        "created_at": user["created_at"],
    }


def issue_session_token(
    user_id: str,
    *,
    ttl_hours: int | None = None,
    db_path: Path | str | None = None,
) -> str:
    """Create a revocable session in SQLite and return the raw bearer token."""
    ttl = ttl_hours if ttl_hours is not None else get_settings().session_ttl_hours
    raw_token = secrets.token_urlsafe(32)
    expires_at = (datetime.now(timezone.utc) + timedelta(hours=ttl)).isoformat()
    create_session(
        user_id=user_id,
        token_hash=hash_token(raw_token),
        expires_at=expires_at,
        db_path=db_path,
    )
    return raw_token


def register_user(
    *,
    name: str,
    email: str,
    password: str,
    db_path: Path | str | None = None,
) -> tuple[dict[str, Any], str]:
    """Create a new user account with hashed password and issue an auth token."""
    normalized_email = email.strip().lower()
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ValueError("Name must not be empty.")
    if "@" not in normalized_email or "." not in normalized_email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    if get_user_by_email(normalized_email, db_path=db_path) is not None:
        raise FileExistsError("An account with this email already exists.")

    pw_hash = hash_password(password)
    user = create_user(
        email=normalized_email,
        name=cleaned_name,
        hashed_password=pw_hash,
        db_path=db_path,
    )
    token = issue_session_token(user["id"], db_path=db_path)
    return sanitize_user(user), token


def authenticate_user(
    *,
    email: str,
    password: str,
    db_path: Path | str | None = None,
) -> tuple[dict[str, Any], str] | None:
    """Authenticate credentials and return (public_user, bearer_token) or None."""
    normalized_email = email.strip().lower()
    user = get_user_by_email(normalized_email, db_path=db_path)
    if user is None or not verify_password(password, user.get("hashed_password")):
        return None
    token = issue_session_token(user["id"], db_path=db_path)
    return sanitize_user(user), token


def resolve_user_from_token(
    raw_token: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Validate an active non-expired session token and return the owning user."""
    if not raw_token or not raw_token.strip():
        return None
    record = get_session_with_user(hash_token(raw_token.strip()), db_path=db_path)
    if record is None or record.get("revoked_at") is not None:
        return None
    try:
        expires_at = datetime.fromisoformat(record["expires_at"])
    except (ValueError, TypeError):
        return None
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= datetime.now(timezone.utc):
        return None
    return sanitize_user(record)


def logout_token(raw_token: str, db_path: Path | str | None = None) -> bool:
    """Revoke an active bearer session token."""
    if not raw_token or not raw_token.strip():
        return False
    return revoke_session(hash_token(raw_token.strip()), db_path=db_path)
