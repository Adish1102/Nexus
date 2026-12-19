"""Authentication routers (Task 7.6).

POST /api/v1/auth/login    exchange DB credentials for a JWT (public)
GET  /api/v1/auth/me       the caller's principal (JWT or legacy token)

Login error mapping (ADR-038): JWT not configured / secret too short → 503
with an actionable hint; database unreachable → 503 generic; unknown user
or wrong password → 401 with ONE indistinguishable message (no user
enumeration). User provisioning is CLI-only — deliberately no registration
or user-management endpoints exist.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.exc import SQLAlchemyError

from nexus.api.core.auth import (
    JWT_SECRET_ENV_VAR,
    MIN_SECRET_LENGTH,
    create_access_token,
    jwt_secret,
    jwt_ttl_seconds,
    require_auth,
)
from nexus.api.schemas_auth import LoginRequest, LoginResponse, MeResponse
from nexus.api.services import users as users_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse)
def login(body: LoginRequest) -> dict[str, object]:
    """Exchange database credentials for a JWT (public endpoint).

    503 until NEXUS_JWT_SECRET (>= 32 chars) is configured.
    """
    if len(jwt_secret()) < MIN_SECRET_LENGTH:
        raise HTTPException(
            status_code=503,
            detail=(
                f"authentication not configured — set {JWT_SECRET_ENV_VAR} "
                f"to at least {MIN_SECRET_LENGTH} characters"
            ),
        )
    try:
        role = users_service.authenticate(body.username, body.password)
    except SQLAlchemyError:
        logger.error("login failed: auth.users unreachable")
        raise HTTPException(
            status_code=503, detail="authentication backend unavailable"
        ) from None
    if role is None:
        raise HTTPException(status_code=401, detail="invalid username or password")
    try:
        token = create_access_token(body.username, role)
    except ValueError as exc:  # secret became unusable between the two checks
        raise HTTPException(status_code=503, detail=str(exc)) from None
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": jwt_ttl_seconds(),
        "username": body.username,
        "role": role,
    }


@router.get("/me", response_model=MeResponse, dependencies=[Depends(require_auth)])
def me(request: Request) -> dict[str, str]:
    """The caller's principal: username, role and auth mode (`jwt` or `shared_token`)."""
    mode = getattr(request.state, "auth_mode", "open")
    username = getattr(request.state, "username", "")
    if mode == "open" or not username:
        # No principal exists (auth disabled) — there is no identity to report.
        raise HTTPException(
            status_code=401,
            detail="not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {
        "username": username,
        "role": getattr(request.state, "role", ""),
        "auth_mode": mode,
    }
