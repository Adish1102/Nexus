"""JWT authentication and role authorization for the NEXUS API (Task 7.6).

Implements the user-confirmed Q2 auth model: database users, stdlib
``hashlib.scrypt`` password hashing (no passlib), pyjwt HS256 tokens, and
three roles — ``admin`` / ``analyst`` / ``viewer`` (see ADR-038).

Two dependencies build on the untouched Task-7.2 ``require_token``:

- ``require_auth`` — accepts EITHER a valid JWT (when NEXUS_JWT_SECRET is
  configured) OR the legacy shared ``NEXUS_API_TOKEN`` bearer (kept verbatim
  for backward compatibility, role ``admin``). Both mechanisms unset = open
  local development, byte-identical to the Task-6.7 posture. When
  NEXUS_JWT_SECRET IS configured, authentication is fail-closed: a missing
  or invalid bearer is rejected 401 even if NEXUS_API_TOKEN is unset.
  The principal is stashed on ``request.state`` (username, role, auth_mode).
- ``require_role(minimum)`` — route-level guard (viewer < analyst < admin).
  Open mode (no principal) passes: the pre-7.6 routes were open by design
  and must stay reachable without credentials when nothing is configured.

Secrets are read live from the environment on every request/call (same
pattern as ``NEXUS_API_TOKEN``) so tests can monkeypatch and operators can
rotate without a restart. NEXUS_JWT_SECRET must be >= 32 characters.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import time
from typing import Annotated, Any

import jwt
from fastapi import Header, HTTPException, Request

from nexus.api.core.security import TOKEN_ENV_VAR, require_token

logger = logging.getLogger(__name__)

JWT_SECRET_ENV_VAR = "NEXUS_JWT_SECRET"
JWT_TTL_ENV_VAR = "NEXUS_JWT_TTL_MINUTES"
JWT_ALGORITHM = "HS256"
MIN_SECRET_LENGTH = 32
DEFAULT_TTL_MINUTES = 480  # one working day

ROLES: tuple[str, ...] = ("admin", "analyst", "viewer")
ROLE_RANK: dict[str, int] = {role: rank for rank, role in enumerate(reversed(ROLES))}
# viewer=0, analyst=1, admin=2

# scrypt parameters (stdlib; ~16 MB per hash at n=16384, r=8)
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_SALT_BYTES = 16
# Upper bounds for parameters parsed OUT of a stored hash (a tampered row
# must not be able to allocate unbounded memory during verification).
_MAX_SCRYPT_MEMORY = 64 * 1024 * 1024  # 64 MB


# ------------------------------------------------------------- passwords


def hash_password(password: str) -> str:
    """Hash with stdlib scrypt: ``scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>``."""
    salt = secrets.token_bytes(_SCRYPT_SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return (
        f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}$"
        f"{salt.hex()}${derived.hex()}"
    )


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verification; malformed/tampered hashes fail closed."""
    parts = stored.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
    except ValueError:
        return False
    # Bound parameters parsed from storage (anti-DoS) before deriving.
    if not (1024 <= n <= 2**20 and 1 <= r <= 32 and 1 <= p <= 16):
        return False
    if 128 * n * r * p > _MAX_SCRYPT_MEMORY:
        return False
    try:
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
    except ValueError:
        return False
    return hmac.compare_digest(derived, expected)


# ----------------------------------------------------------------- JWT


def jwt_secret() -> str:
    """Live-read the signing secret (empty string = JWT auth not configured)."""
    return os.environ.get(JWT_SECRET_ENV_VAR, "")


def jwt_ttl_seconds() -> int:
    raw = os.environ.get(JWT_TTL_ENV_VAR, "")
    try:
        minutes = int(raw) if raw else DEFAULT_TTL_MINUTES
    except ValueError:
        logger.warning(
            "invalid %s=%r — using default %d", JWT_TTL_ENV_VAR, raw, DEFAULT_TTL_MINUTES
        )
        minutes = DEFAULT_TTL_MINUTES
    return max(1, minutes) * 60


def create_access_token(username: str, role: str) -> str:
    """Sign an HS256 token; raises ValueError when the secret is unusable."""
    secret = jwt_secret()
    if len(secret) < MIN_SECRET_LENGTH:
        raise ValueError(
            f"{JWT_SECRET_ENV_VAR} must be set to at least {MIN_SECRET_LENGTH} characters"
        )
    now = int(time.time())
    payload: dict[str, Any] = {
        "sub": username,
        "role": role,
        "iat": now,
        "exp": now + jwt_ttl_seconds(),
    }
    return jwt.encode(payload, secret, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict[str, Any] | None:
    """Decode a JWT; None when unconfigured, malformed, expired, or forged."""
    secret = jwt_secret()
    if len(secret) < MIN_SECRET_LENGTH:
        return None
    try:
        claims = jwt.decode(token, secret, algorithms=[JWT_ALGORITHM])
    except jwt.InvalidTokenError:
        return None
    if not isinstance(claims.get("sub"), str) or claims.get("role") not in ROLES:
        return None  # structurally invalid claims fail closed
    return claims


# ---------------------------------------------------------- dependencies


def _set_principal(request: Request, username: str, role: str, mode: str) -> None:
    request.state.username = username
    request.state.role = role
    request.state.auth_mode = mode


def require_auth(
    request: Request,
    authorization: Annotated[str | None, Header(include_in_schema=False)] = None,
) -> None:
    """FastAPI dependency: JWT or legacy shared-token principal (see module doc)."""
    bearer = (
        authorization[len("Bearer ") :]
        if authorization is not None and authorization.startswith("Bearer ")
        else None
    )
    if bearer is not None:
        claims = decode_token(bearer)
        if claims is not None:
            _set_principal(request, claims["sub"], claims["role"], "jwt")
            return
    # Not (a valid) JWT — fall through to the untouched legacy check, but
    # fail closed when JWT auth is the only mechanism configured.
    if jwt_secret() and not os.environ.get(TOKEN_ENV_VAR, ""):
        logger.warning("rejected request with missing/invalid bearer token (JWT)")
        raise HTTPException(
            status_code=401,
            detail="missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    # Legacy semantics byte-identical to Task 6.7: 401 when NEXUS_API_TOKEN
    # is set and the bearer does not match; open (role None) when unset.
    require_token(authorization=authorization)
    if os.environ.get(TOKEN_ENV_VAR, ""):
        _set_principal(request, "shared_token", "admin", "shared_token")
    else:
        _set_principal(request, "", "", "open")


def require_role(minimum: str) -> Any:
    """Route-level dependency factory: enforce ``role >= minimum``.

    Open mode (auth_mode ``open``, role ``\"\"``) passes — the pre-7.6 API
    was open when no mechanism is configured and must stay reachable.
    """
    if minimum not in ROLE_RANK:
        raise ValueError(f"unknown role {minimum!r}")

    def _guard(request: Request) -> None:
        mode = getattr(request.state, "auth_mode", "open")
        role = getattr(request.state, "role", "")
        if mode == "open":
            return
        if ROLE_RANK.get(role, -1) < ROLE_RANK[minimum]:
            logger.warning("role %r denied (needs >= %s)", role or "?", minimum)
            raise HTTPException(
                status_code=403,
                detail=f"requires role {minimum} or higher",
            )

    return _guard
