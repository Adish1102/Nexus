"""Bearer-token dependency for the NEXUS API (Task 7.2; posture from 6.7).

Behavior is byte-identical to the Task-6.7 inline check: when the
NEXUS_API_TOKEN environment variable is set, protected routes require
`Authorization: Bearer <token>` (constant-time comparison, 401 + WWW-
Authenticate otherwise); unset = open, for local development.

The token is read from os.environ on EVERY request (not cached in settings)
so tests can toggle it with monkeypatch and operators can rotate it without a
restart.
"""

from __future__ import annotations

import logging
import os
import secrets
from typing import Annotated

from fastapi import Header, HTTPException

logger = logging.getLogger(__name__)

TOKEN_ENV_VAR = "NEXUS_API_TOKEN"


def require_token(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """FastAPI dependency: enforce the optional shared bearer token."""
    token = os.environ.get(TOKEN_ENV_VAR, "")
    if not token:
        return  # token auth disabled for local development
    expected = f"Bearer {token}"
    if authorization is None or not secrets.compare_digest(authorization, expected):
        logger.warning("rejected request with missing/invalid bearer token")
        raise HTTPException(
            status_code=401,
            detail=f"missing or invalid bearer token ({TOKEN_ENV_VAR})",
            headers={"WWW-Authenticate": "Bearer"},
        )
