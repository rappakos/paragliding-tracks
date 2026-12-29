"""Who owns the tracks and bookmarks of a request."""
from __future__ import annotations

from fastapi import Header

from app.config import settings


def owner_token(x_owner_token: str = Header(default="")) -> str:
    """The configured fixed owner if there is one, else the random ID the browser sends."""
    return settings.fixed_owner_token or x_owner_token
