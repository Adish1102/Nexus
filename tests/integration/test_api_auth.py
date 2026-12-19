"""Integration guards for Task 7.6 — live auth against `auth.users`.

Skips when PostgreSQL is unreachable (project pattern). Users are created
with a per-run unique suffix and deleted at fixture teardown; the setup
also clears any leftovers from a previously crashed run.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from nexus.api import create_app
from nexus.api.app import TOKEN_ENV_VAR
from nexus.api.core.auth import (
    JWT_SECRET_ENV_VAR,
    decode_token,
    verify_password,
)
from nexus.api.services import users as users_service
from nexus.db.connection import get_engine

SECRET = "integration-test-secret-" + "k" * 40  # >= 32 chars
TOP_CUSTOMER = "7b0eaf68a16e4808e5388c67345033c9"  # retention rank 1
PREFIX = "t76"  # cleanup marker: left(username, 4) = 't76_'


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def engine() -> Engine:
    eng = get_engine()
    if not _reachable(eng):
        pytest.skip("PostgreSQL not reachable")
    return eng


@pytest.fixture(scope="module")
def auth_env(engine: Engine):
    mp = pytest.MonkeyPatch()
    mp.setenv(JWT_SECRET_ENV_VAR, SECRET)
    mp.delenv(TOKEN_ENV_VAR, raising=False)
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def client(auth_env) -> TestClient:
    return TestClient(create_app())


@pytest.fixture(scope="module")
def creds(engine: Engine) -> dict[str, tuple[str, str]]:
    """role -> (username, password); cleaned up best-effort at teardown."""
    suffix = uuid.uuid4().hex[:8]
    made = {
        "analyst": (f"t76_an_{suffix}", "analyst-pass-123"),
        "viewer": (f"t76_vw_{suffix}", "viewer-pass-123"),
        "admin": (f"t76_ad_{suffix}", "admin-pass-123"),
    }
    with get_engine().begin() as conn:  # clear crashed-run leftovers
        conn.execute(text("DELETE FROM auth.users WHERE left(username, 4) = 't76_'"))
    for role, (name, password) in made.items():
        users_service.create_user(name, role, password)
    try:
        yield made
    finally:
        with get_engine().begin() as conn:
            conn.execute(text("DELETE FROM auth.users WHERE left(username, 4) = 't76_'"))


def _login(client: TestClient, username: str, password: str):
    return client.post(
        "/api/v1/auth/login", json={"username": username, "password": password}
    )


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ------------------------------------------------------------- schema


def test_auth_users_table_has_the_declared_shape_and_checks(engine: Engine):
    with engine.connect() as conn:
        cols = {
            r[0]: r[1]
            for r in conn.exec_driver_sql(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = 'auth' AND table_name = 'users'"
            ).fetchall()
        }
        checks = {
            r[0]
            for r in conn.exec_driver_sql(
                "SELECT constraint_name FROM information_schema.table_constraints "
                "WHERE table_schema = 'auth' AND table_name = 'users' "
                "AND constraint_type = 'CHECK'"
            ).fetchall()
        }
    assert cols == {
        "username": "text",
        "role": "text",
        "password_hash": "text",
        "created_at": "timestamp with time zone",
    }
    # the two explicit checks exist (PG also reports NOT NULL as CHECKs)
    assert {"users_role_check", "users_username_check"} <= checks
    # the DB layer enforces the role enum even against direct SQL
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO auth.users (username, role, password_hash) "
            "VALUES ('probe_bad_role', 'superuser', 'x')"
        )
    # and the analyst account cannot read hashes (no grant on auth schema)
    with engine.connect() as conn:
        assert not conn.exec_driver_sql(
            "SELECT has_table_privilege('nexus_readonly', 'auth.users', 'SELECT')"
        ).scalar()


def test_passwords_are_stored_scrypt_hashes_never_plaintext(engine, creds):
    _role, (name, password) = "analyst", creds["analyst"]
    with engine.connect() as conn:
        stored = conn.execute(
            text("SELECT password_hash FROM auth.users WHERE username = :u"),
            {"u": name},
        ).scalar()
    assert stored.startswith("scrypt$")
    assert password not in stored
    assert verify_password(password, stored) is True
    assert verify_password("wrong-password", stored) is False


# -------------------------------------------------------- login / me


def test_login_me_and_bad_credentials_flow(client, creds):
    name, password = creds["analyst"]
    r = _login(client, name, password)
    assert r.status_code == 200
    body = r.json()
    assert body["role"] == "analyst" and body["token_type"] == "bearer"
    assert password not in r.text  # the credential never echoes back
    claims = decode_token(body["access_token"])
    assert claims is not None and claims["sub"] == name and claims["role"] == "analyst"

    me = client.get("/api/v1/auth/me", headers=_bearer(body["access_token"]))
    assert me.status_code == 200
    assert me.json() == {"username": name, "role": "analyst", "auth_mode": "jwt"}

    wrong = _login(client, name, "wrong-password")
    unknown = _login(client, "t76_ghost_user", "wrong-password")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()  # no user enumeration


def test_a_jwt_reads_every_read_endpoint(client, creds):
    name, password = creds["viewer"]
    token = _login(client, name, password).json()["access_token"]
    for path in ("/api/v1/decisions", "/api/v1/models", "/api/v1/summary"):
        assert client.get(path, headers=_bearer(token)).status_code == 200, path


# -------------------------------------------------------- role matrix


def test_viewer_reads_but_cannot_score(client, creds):
    name, password = creds["viewer"]
    token = _login(client, name, password).json()["access_token"]
    r = client.post(
        "/api/v1/predictions", json={"customer_ids": [TOP_CUSTOMER]},
        headers=_bearer(token),
    )
    assert r.status_code == 403
    assert r.json() == {"detail": "requires role analyst or higher"}


def test_analyst_scores_and_matches_the_phase6_anchor(client, creds):
    name, password = creds["analyst"]
    token = _login(client, name, password).json()["access_token"]
    r = client.post(
        "/api/v1/predictions", json={"customer_ids": [TOP_CUSTOMER]},
        headers=_bearer(token),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["scored"] == 1
    # same pipeline, same anchor as Task 7.4 / the retention artefact
    assert body["predictions"][0]["churn"]["p_reorder_raw"] == pytest.approx(
        0.5119006016500481, abs=1e-12
    )


def test_admin_can_score_too(client, creds):
    name, password = creds["admin"]
    token = _login(client, name, password).json()["access_token"]
    r = client.post(
        "/api/v1/predictions", json={"customer_ids": [TOP_CUSTOMER]},
        headers=_bearer(token),
    )
    assert r.status_code == 200


# ------------------------------------------------- legacy compatibility


def test_legacy_shared_token_keeps_full_access(client, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "legacy-shared-token")
    summary = client.get("/api/v1/summary", headers=_bearer("legacy-shared-token"))
    assert summary.status_code == 200
    me = client.get("/api/v1/auth/me", headers=_bearer("legacy-shared-token"))
    assert me.json() == {
        "username": "shared_token",
        "role": "admin",
        "auth_mode": "shared_token",
    }
    # admin >= analyst, so the legacy token can still score
    r = client.post(
        "/api/v1/predictions", json={"customer_ids": [TOP_CUSTOMER]},
        headers=_bearer("legacy-shared-token"),
    )
    assert r.status_code == 200
    # and a wrong legacy bearer is still 401 with WWW-Authenticate
    bad = client.get("/api/v1/summary", headers=_bearer("wrong"))
    assert bad.status_code == 401
    assert bad.headers.get("WWW-Authenticate") == "Bearer"


# ------------------------------------------------- provisioning surface


def test_duplicate_user_is_rejected(creds):
    name, password = creds["viewer"]
    with pytest.raises(ValueError, match="already exists"):
        users_service.create_user(name, "viewer", password)


def test_no_http_user_management_surface_exists(client):
    """ADR-038: provisioning is CLI-only — no registration/admin endpoints."""
    assert client.post("/api/v1/users", json={}).status_code == 404
    assert client.post("/api/v1/auth/register", json={}).status_code == 404
    paths = client.get("/openapi.json").json()["paths"]
    assert not [p for p in paths if "register" in p or p.endswith("/users")]
    assert "/api/v1/auth/login" in paths and "/api/v1/auth/me" in paths
