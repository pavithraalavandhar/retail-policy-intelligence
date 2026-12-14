"""Shared API dependencies.

require_local is a temporary guard until authentication is added: only the direct socket peer
counts (forwarded headers are ignored). When auth lands, replace it here and every router that
depends on it is protected in one place.
"""
from uuid import UUID

from fastapi import HTTPException, Request


from app.security.auth import current_user
from fastapi import Depends

def require_local(user: dict = Depends(current_user)) -> dict:
    """Backward-compatible dependency name; now enforces JWT."""
    return user


def valid_uuid(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError as exc:
        raise HTTPException(422, "Invalid UUID") from exc


def check_pagination(limit: int, offset: int) -> None:
    if not 1 <= limit <= 100 or offset < 0:
        raise HTTPException(422, "limit must be 1-100 and offset >= 0")
