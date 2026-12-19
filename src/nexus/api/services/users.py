"""Database-backed API users (Task 7.6) — table ``auth.users``.

Provisioning is CLI-only on purpose (``python -m nexus.api.user_admin``):
a remote "create user" endpoint would be an attack surface with no gain —
operators have database/CLI access, attackers do not (ADR-038).

Password hashing is stdlib scrypt via ``core.auth`` (no passlib). The
service layer validates usernames/roles before touching the database; the
table's CHECK constraints are the second line of defence. ``authenticate``
returns the role on success and ``None`` on ANY failure (wrong password,
unknown user, malformed stored hash) so callers cannot enumerate users —
database reachability errors still raise ``SQLAlchemyError`` for the route
to map to 503.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from nexus.api.core.auth import ROLES, hash_password, verify_password
from nexus.db.connection import get_engine

logger = logging.getLogger(__name__)

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,63}$")
MIN_PASSWORD_LENGTH = 8

# Fixed-format decoy hash (all-zero salt/digest): lets ``authenticate``
# burn exactly one scrypt derivation for unknown users so timing matches the
# wrong-password path (no user enumeration). Not a stored credential.
_DECOY_HASH = f"scrypt$16384$8$1${'00' * 16}${'00' * 32}"


def _validate(username: str, role: str, password: str | None) -> None:
    if not USERNAME_RE.match(username):
        raise ValueError(
            "username must be 3-64 chars: lowercase letters, digits, '_', '.', '-' "
            "(starting with a letter or digit)"
        )
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    if password is not None and len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")


def create_user(username: str, role: str, password: str) -> None:
    """Insert a user; ValueError on bad input, IntegrityError on duplicate."""
    _validate(username, role, password)
    try:
        with get_engine().connect() as conn:
            conn.execute(
                text(
                    "INSERT INTO auth.users (username, role, password_hash) "
                    "VALUES (:u, :r, :h)"
                ),
                {"u": username, "r": role, "h": hash_password(password)},
            )
            conn.commit()
    except IntegrityError as exc:
        raise ValueError(f"user {username!r} already exists") from exc
    logger.info("created API user %s with role %s", username, role)


def set_password(username: str, password: str) -> bool:
    """Rotate a user's password; False when the user does not exist."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    with get_engine().connect() as conn:
        result = conn.execute(
            text("UPDATE auth.users SET password_hash = :h WHERE username = :u"),
            {"u": username, "h": hash_password(password)},
        )
        conn.commit()
    return result.rowcount == 1


def authenticate(username: str, password: str) -> str | None:
    """Return the user's role on success, None on any auth failure.

    Raises SQLAlchemyError only when the database itself is unreachable —
    the login route maps that to 503 (distinct from 401 bad credentials).
    """
    with get_engine().connect() as conn:
        row: Any = conn.execute(
            text("SELECT role, password_hash FROM auth.users WHERE username = :u"),
            {"u": username},
        ).fetchone()
    if row is None:
        # Burn comparable time so unknown-user and wrong-password are
        # indistinguishable (no user enumeration via timing).
        verify_password(password, _DECOY_HASH)
        return None
    role, stored = row
    if not verify_password(password, stored):
        return None
    if role not in ROLES:
        logger.error("user %s has invalid role %r in auth.users", username, role)
        return None
    return str(role)


def list_users() -> list[dict[str, str]]:
    """Operator view: usernames + roles only (never hashes)."""
    with get_engine().connect() as conn:
        rows = conn.execute(
            text("SELECT username, role, created_at FROM auth.users ORDER BY username")
        ).fetchall()
    return [
        {"username": r[0], "role": r[1], "created_at": r[2].isoformat()} for r in rows
    ]
