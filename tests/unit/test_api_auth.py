"""Unit guards for Task 7.6 — JWT auth, roles, login, CORS.

No database required: password/ JWT primitives are tested directly, the
login route runs against a monkeypatched ``users.authenticate``, and the
scoring route runs against a monkeypatched ``score_customers`` so role
enforcement is proven to fire BEFORE any warehouse work. Live flows are
guarded in tests/integration/test_api_auth.py.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import jwt as pyjwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import Request

from nexus.api import create_app
from nexus.api.app import TOKEN_ENV_VAR
from nexus.api.core import auth as auth_core
from nexus.api.core.auth import (
    DEFAULT_TTL_MINUTES,
    JWT_SECRET_ENV_VAR,
    JWT_TTL_ENV_VAR,
    MIN_SECRET_LENGTH,
    ROLES,
    create_access_token,
    decode_token,
    hash_password,
    require_auth,
    require_role,
    verify_password,
)
from nexus.api.services import inference as inference_service
from nexus.api.services import users as users_service
from nexus.api.user_admin import build_parser
from nexus.api.user_admin import main as user_admin_main

SECRET = "unit-test-secret-" + "z" * 40  # >= MIN_SECRET_LENGTH
CANNED_SCORE = {
    "snapshot": "2018-06-01",
    "bundle_shas": {"churn": "aa"},
    "requested": 1,
    "scored": 1,
    "not_found": [],
    "predictions": [],
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture
def jwt_env(monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, SECRET)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    monkeypatch.delenv(JWT_TTL_ENV_VAR, raising=False)
    return monkeypatch


def _token(sub: str = "alice", role: str = "analyst", secret: str = SECRET, **extra) -> str:
    now = int(time.time())
    payload = {"sub": sub, "role": role, "iat": now, "exp": now + 600, **extra}
    return pyjwt.encode(payload, secret, algorithm="HS256")


def _request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/", "headers": []})


# ------------------------------------------------------------ passwords


def test_hash_password_format_and_verify_roundtrip():
    stored = hash_password("correct-horse-battery")
    parts = stored.split("$")
    assert parts[0] == "scrypt" and parts[1:4] == ["16384", "8", "1"]
    assert len(parts) == 6 and "correct-horse-battery" not in stored
    assert verify_password("correct-horse-battery", stored) is True
    assert verify_password("wrong-password", stored) is False
    # unique salt: hashing the same password twice differs
    assert hash_password("correct-horse-battery") != stored


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "not-a-hash",
        "bcrypt$16384$8$1$00$00",  # unknown scheme
        "scrypt$abc$8$1$00$00",  # non-numeric params
        "scrypt$16384$8$1$zz",  # wrong field count / bad hex
        "scrypt$16384$8$1$0011$deadbeef",  # digest length mismatch vs derive
        "scrypt$512$8$1$" + "00" * 16 + "$" + "00" * 32,  # n below lower bound
        "scrypt$1048577$8$1$" + "00" * 16 + "$" + "00" * 32,  # n above bound
        "scrypt$65536$32$16$" + "00" * 16 + "$" + "00" * 32,  # >64 MB: DoS bound
    ],
)
def test_verify_password_fails_closed_on_malformed_or_tampered_hashes(bad):
    assert verify_password("anything", bad) is False


def test_verify_password_rejects_a_tampered_digest():
    stored = hash_password("correct-horse-battery")
    head, digest = stored.rsplit("$", 1)
    flipped = ("0" if digest[0] != "0" else "1") + digest[1:]
    assert verify_password("correct-horse-battery", f"{head}${flipped}") is False


def test_verify_password_fails_closed_when_scrypt_rejects_the_params():
    # n parses and is inside the declared bounds but is not a power of two:
    # hashlib.scrypt itself raises ValueError — the last fail-closed branch.
    bad = "scrypt$1500$8$1$" + "00" * 16 + "$" + "00" * 32
    assert verify_password("anything", bad) is False


# ------------------------------------------------------------------ JWT


def test_create_access_token_roundtrips_with_expected_claims(jwt_env):
    token = create_access_token("alice", "analyst")
    claims = decode_token(token)
    assert claims is not None
    assert claims["sub"] == "alice" and claims["role"] == "analyst"
    assert claims["exp"] - claims["iat"] == DEFAULT_TTL_MINUTES * 60


def test_token_ttl_honors_env_override(jwt_env, monkeypatch):
    monkeypatch.setenv(JWT_TTL_ENV_VAR, "30")
    claims = decode_token(create_access_token("alice", "viewer"))
    assert claims is not None
    assert claims["exp"] - claims["iat"] == 1800


def test_token_ttl_falls_back_to_the_default_on_an_unparsable_value(jwt_env, monkeypatch):
    monkeypatch.setenv(JWT_TTL_ENV_VAR, "not-a-number")
    assert auth_core.jwt_ttl_seconds() == DEFAULT_TTL_MINUTES * 60  # logged warning + default


def test_create_access_token_refuses_unusable_secret(monkeypatch):
    for bad in ("", "short"):
        monkeypatch.setenv(JWT_SECRET_ENV_VAR, bad)
        with pytest.raises(ValueError, match=JWT_SECRET_ENV_VAR):
            create_access_token("alice", "viewer")


@pytest.mark.parametrize(
    "label",
    ["garbage", "wrong secret", "expired", "missing sub", "role outside the enum"],
)
def test_decode_token_failure_modes(label):
    now = int(time.time())
    crafted = {
        "garbage": "not.a.jwt",
        "wrong secret": _token(secret="another-secret-" + "q" * 40),
        "expired": pyjwt.encode(
            {"sub": "a", "role": "viewer", "iat": now - 7200, "exp": now - 3600},
            SECRET,
            algorithm="HS256",
        ),
        "missing sub": pyjwt.encode(
            {"role": "admin", "iat": now, "exp": now + 60}, SECRET, algorithm="HS256"
        ),
        "role outside the enum": _token(role="superuser"),
    }[label]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(JWT_SECRET_ENV_VAR, SECRET)
        assert decode_token(crafted) is None


def test_decode_token_is_none_without_a_secret(monkeypatch):
    monkeypatch.delenv(JWT_SECRET_ENV_VAR, raising=False)
    assert decode_token(_token()) is None  # cannot verify → fail closed


# ------------------------------------------------------- require_auth


def test_require_auth_open_mode_when_nothing_configured(monkeypatch):
    monkeypatch.delenv(JWT_SECRET_ENV_VAR, raising=False)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    request = _request()
    assert require_auth(request=request, authorization=None) is None
    assert request.state.auth_mode == "open"
    assert request.state.role == ""


def test_require_auth_preserves_legacy_token_semantics(monkeypatch):
    monkeypatch.delenv(JWT_SECRET_ENV_VAR, raising=False)
    monkeypatch.setenv(TOKEN_ENV_VAR, "secret-token")
    request = _request()
    require_auth(request=request, authorization="Bearer secret-token")
    assert request.state.auth_mode == "shared_token"
    assert request.state.role == "admin"  # legacy = full access
    with pytest.raises(HTTPException) as exc:  # HTTPException 401
        require_auth(request=_request(), authorization=None)
    assert getattr(exc.value, "status_code", None) == 401
    assert exc.value.headers == {"WWW-Authenticate": "Bearer"}
    with pytest.raises(HTTPException):
        require_auth(request=_request(), authorization="Bearer wrong")


def test_require_auth_accepts_jwt_and_stashes_the_principal(jwt_env):
    request = _request()
    require_auth(request=request, authorization=f"Bearer {_token('bob', 'viewer')}")
    assert request.state.username == "bob"
    assert request.state.role == "viewer"
    assert request.state.auth_mode == "jwt"


def test_require_auth_fails_closed_when_jwt_is_the_only_mechanism(jwt_env):
    for header in (None, "Bearer not-a-jwt", f"Bearer {_token(secret='wrong-secret-' + 'q' * 40)}"):
        with pytest.raises(HTTPException) as exc:
            require_auth(request=_request(), authorization=header)
        assert getattr(exc.value, "status_code", None) == 401
        assert exc.value.headers == {"WWW-Authenticate": "Bearer"}


def test_require_auth_prefers_jwt_then_falls_back_to_the_shared_token(jwt_env, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "legacy-shared")
    # valid JWT wins
    request = _request()
    require_auth(request=request, authorization=f"Bearer {_token('carol', 'analyst')}")
    assert request.state.auth_mode == "jwt" and request.state.role == "analyst"
    # legacy bearer still works (JWT decode fails → require_token passes it)
    request = _request()
    require_auth(request=request, authorization="Bearer legacy-shared")
    assert request.state.auth_mode == "shared_token" and request.state.role == "admin"


# -------------------------------------------------------- require_role


@pytest.mark.parametrize(
    "role,minimum,allowed",
    [
        ("viewer", "viewer", True),
        ("viewer", "analyst", False),
        ("viewer", "admin", False),
        ("analyst", "viewer", True),
        ("analyst", "analyst", True),
        ("analyst", "admin", False),
        ("admin", "admin", True),
        ("", "analyst", True),  # open mode: pre-7.6 posture preserved
    ],
)
def test_require_role_matrix(role, minimum, allowed):
    request = _request()
    request.state.auth_mode = "open" if role == "" else "jwt"
    request.state.role = role
    if allowed:
        assert require_role(minimum)(request) is None
    else:
        with pytest.raises(HTTPException) as exc:
            require_role(minimum)(request)
        assert getattr(exc.value, "status_code", None) == 403


def test_require_role_factory_rejects_unknown_roles():
    with pytest.raises(ValueError, match="unknown role"):
        require_role("superuser")


# ------------------------------------------------------- login endpoint


def test_login_is_503_when_jwt_secret_missing(client, monkeypatch):
    monkeypatch.delenv(JWT_SECRET_ENV_VAR, raising=False)
    r = client.post("/api/v1/auth/login", json={"username": "a", "password": "b"})
    assert r.status_code == 503
    assert JWT_SECRET_ENV_VAR in r.json()["detail"]


def test_login_is_503_when_secret_too_short(client, monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, "short")
    r = client.post("/api/v1/auth/login", json={"username": "a", "password": "b"})
    assert r.status_code == 503
    assert str(MIN_SECRET_LENGTH) in r.json()["detail"]


def test_login_maps_database_failure_to_503_without_leaking(client, jwt_env, monkeypatch):
    def _boom(*_a, **_k):
        raise SQLAlchemyError("connection refused: nexus_admin@secret-host")

    monkeypatch.setattr(users_service, "authenticate", _boom)
    r = client.post("/api/v1/auth/login", json={"username": "a", "password": "b"})
    assert r.status_code == 503
    assert r.json() == {"detail": "authentication backend unavailable"}
    assert "secret-host" not in r.text and "connection refused" not in r.text


def test_login_maps_a_token_signing_failure_to_503(client, jwt_env, monkeypatch):
    """Secret unusable *between* the config check and signing → 503, not 500."""
    monkeypatch.setattr(users_service, "authenticate", lambda _u, _p: "analyst")

    def _unusable(*_a, **_k):
        raise ValueError("secret became unusable")

    monkeypatch.setattr("nexus.api.routes.auth.create_access_token", _unusable)
    r = client.post("/api/v1/auth/login", json={"username": "alice", "password": "pw"})
    assert r.status_code == 503
    assert r.json() == {"detail": "secret became unusable"}


def test_login_bad_credentials_are_one_indistinguishable_401(client, jwt_env, monkeypatch):
    monkeypatch.setattr(users_service, "authenticate", lambda _u, _p: None)
    unknown = client.post("/api/v1/auth/login", json={"username": "ghost", "password": "x"})
    wrong = client.post("/api/v1/auth/login", json={"username": "alice", "password": "x"})
    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json() == wrong.json() == {"detail": "invalid username or password"}


def test_login_success_returns_a_working_token(client, jwt_env, monkeypatch):
    monkeypatch.setattr(users_service, "authenticate", lambda _u, _p: "analyst")
    r = client.post("/api/v1/auth/login", json={"username": "alice", "password": "pw"})
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["role"] == "analyst" and body["username"] == "alice"
    assert body["expires_in"] == DEFAULT_TTL_MINUTES * 60
    claims = decode_token(body["access_token"])
    assert claims is not None and claims["sub"] == "alice"
    assert claims["exp"] - claims["iat"] == body["expires_in"]
    # and the token authenticates
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200
    assert me.json() == {"username": "alice", "role": "analyst", "auth_mode": "jwt"}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"username": "a"},  # missing password
        {"username": "", "password": "x"},
        {"username": "a", "password": ""},
        {"username": "a", "password": "x", "extra": 1},
    ],
)
def test_login_request_validation_is_422(client, jwt_env, body):
    assert client.post("/api/v1/auth/login", json=body).status_code == 422


def test_me_is_401_in_open_mode_and_without_credentials(client, jwt_env):
    assert client.get("/api/v1/auth/me").status_code == 401  # jwt-only, no header
    jwt_env.delenv(JWT_SECRET_ENV_VAR, raising=False)  # nothing configured → open
    r = client.get("/api/v1/auth/me")
    assert r.status_code == 401  # there is no identity to report
    assert r.headers.get("WWW-Authenticate") == "Bearer"


def test_me_reports_the_legacy_shared_token_principal(client, jwt_env, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "legacy-shared")
    r = client.get(
        "/api/v1/auth/me", headers={"Authorization": "Bearer legacy-shared"}
    )
    assert r.status_code == 200
    assert r.json() == {"username": "shared_token", "role": "admin", "auth_mode": "shared_token"}


# --------------------------------------------------- RBAC on scoring


@pytest.fixture
def score_spy(monkeypatch):
    calls: list[list[str]] = []

    def _fake(ids):
        calls.append(list(ids))
        return {**CANNED_SCORE, "requested": len(ids), "scored": len(ids)}

    monkeypatch.setattr(inference_service, "score_customers", _fake)
    return calls


def _post_predictions(client, token: str | None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post("/api/v1/predictions", json={"customer_ids": ["x"]}, headers=headers)


def test_viewer_cannot_score_and_the_pipeline_is_never_touched(client, jwt_env, score_spy):
    token = _token("v", "viewer")
    r = _post_predictions(client, token)
    assert r.status_code == 403
    assert r.json() == {"detail": "requires role analyst or higher"}
    assert score_spy == []  # rejected before any warehouse work


def test_analyst_and_admin_and_legacy_token_can_score(client, jwt_env, score_spy, monkeypatch):
    for token in (_token("a", "analyst"), _token("b", "admin")):
        assert _post_predictions(client, token).status_code == 200
    monkeypatch.setenv(TOKEN_ENV_VAR, "legacy-shared")
    assert _post_predictions(client, "legacy-shared").status_code == 200
    assert len(score_spy) == 3


def test_scoring_stays_open_when_auth_is_not_configured(client, monkeypatch, score_spy):
    monkeypatch.delenv(JWT_SECRET_ENV_VAR, raising=False)
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    assert _post_predictions(client, None).status_code == 200  # pre-7.6 posture


# ---------------------------------------------------------------- CORS


@pytest.fixture
def cors_settings(monkeypatch):
    """Apply origins, clear the settings cache, restore afterwards."""
    from nexus.api.core.config import get_settings

    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_cors_middleware_applies_only_configured_origins(cors_settings):
    cors_settings.setenv("NEXUS_CORS_ORIGINS", "http://localhost:5173, https://x.test")
    from nexus.api.core.config import get_settings

    get_settings.cache_clear()
    app_client = TestClient(create_app())
    r = app_client.get(
        "/health", headers={"Origin": "http://localhost:5173"}
    )
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert r.headers.get("access-control-allow-credentials") is None  # no wildcard+creds
    # unlisted origin gets nothing
    r = app_client.get("/health", headers={"Origin": "https://evil.test"})
    assert "access-control-allow-origin" not in r.headers
    # preflight for the bearer header the frontend will send
    pre = app_client.options(
        "/api/v1/summary",
        headers={
            "Origin": "https://x.test",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert pre.status_code == 200
    assert pre.headers.get("access-control-allow-origin") == "https://x.test"
    assert "authorization" in pre.headers.get("access-control-allow-headers", "").lower()


def test_cors_is_not_applied_when_origins_are_empty(cors_settings):
    cors_settings.delenv("NEXUS_CORS_ORIGINS", raising=False)
    from nexus.api.core.config import get_settings

    get_settings.cache_clear()
    r = TestClient(create_app()).get("/health", headers={"Origin": "http://localhost:5173"})
    assert "access-control-allow-origin" not in r.headers  # byte-identical default


# ------------------------------------------------------- user validation


def test_create_user_validates_before_touching_the_database(monkeypatch):
    def _no_db():
        raise AssertionError("database must not be reached for invalid input")

    monkeypatch.setattr(users_service, "get_engine", _no_db)
    for username, role, password in [
        ("Ab", "analyst", "long-enough"),  # uppercase
        ("x", "analyst", "long-enough"),  # too short
        ("-starts-bad", "analyst", "long-enough"),
        ("has space", "analyst", "long-enough"),
        ("ok_name", "superuser", "long-enough"),  # bad role
        ("ok_name", "analyst", "short"),  # weak password
    ]:
        with pytest.raises(ValueError):
            users_service.create_user(username, role, password)


def test_role_enum_is_the_declared_three():
    assert ROLES == ("admin", "analyst", "viewer")


# ------------------------------------------- user store fail-safety (fake DB)


class _FakeResult:
    def __init__(self, rowcount: int = 0, rows: tuple = ()):
        self.rowcount = rowcount
        self._rows = list(rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class _FakeConnection:
    def __init__(self, result: _FakeResult):
        self._result = result

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def execute(self, *_args, **_kwargs):
        return self._result

    def commit(self):
        pass


class _FakeEngine:
    """Duck-typed get_engine() replacement: connect() → context manager."""

    def __init__(self, result: _FakeResult):
        self._result = result

    def connect(self):
        return _FakeConnection(self._result)


def test_set_password_rotates_or_reports_a_missing_user(monkeypatch):
    monkeypatch.setattr(users_service, "get_engine", lambda: _FakeEngine(_FakeResult(1)))
    assert users_service.set_password("alice", "rotated-pass-12") is True
    monkeypatch.setattr(users_service, "get_engine", lambda: _FakeEngine(_FakeResult(0)))
    assert users_service.set_password("ghost", "rotated-pass-12") is False
    with pytest.raises(ValueError, match="at least"):
        users_service.set_password("alice", "short")  # rejected before any DB work


def test_authentication_never_accepts_a_role_outside_the_enum(monkeypatch):
    """A corrupt row (right password, invalid role) must fail closed."""
    stored = hash_password("valid-password-12")
    monkeypatch.setattr(
        users_service,
        "get_engine",
        lambda: _FakeEngine(_FakeResult(rows=[("superuser", stored)])),
    )
    assert users_service.authenticate("alice", "valid-password-12") is None
    monkeypatch.setattr(
        users_service,
        "get_engine",
        lambda: _FakeEngine(_FakeResult(rows=[("analyst", stored)])),
    )
    assert users_service.authenticate("alice", "valid-password-12") == "analyst"


def test_list_users_returns_the_operator_view_without_hashes(monkeypatch):
    stamp = datetime(2026, 12, 18, tzinfo=UTC)
    rows = [("alice", "admin", stamp), ("bob", "viewer", stamp)]
    monkeypatch.setattr(
        users_service, "get_engine", lambda: _FakeEngine(_FakeResult(rows=rows))
    )
    assert users_service.list_users() == [
        {"username": "alice", "role": "admin", "created_at": stamp.isoformat()},
        {"username": "bob", "role": "viewer", "created_at": stamp.isoformat()},
    ]


# ------------------------------------------------------------------ CLI


def test_cli_parser_shape():
    args = build_parser().parse_args(["create-user", "alice", "--role", "admin"])
    assert (args.command, args.username, args.role) == ("create-user", "alice", "admin")
    assert build_parser().parse_args(["list-users"]).command == "list-users"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["create-user", "alice"])  # --role required
    with pytest.raises(SystemExit):
        build_parser().parse_args(["create-user", "alice", "--role", "root"])  # enum


def test_cli_create_user_reads_password_via_getpass_not_argv(monkeypatch, capsys):
    seen: dict[str, object] = {}

    def _create(username, role, password):
        seen.update(username=username, role=role, password=password)

    monkeypatch.setattr(users_service, "create_user", _create)
    monkeypatch.setattr(
        "nexus.api.user_admin.getpass.getpass",
        lambda prompt: "prompted-secret-9" if "Confirm" not in prompt else "prompted-secret-9",
    )
    assert user_admin_main(["create-user", "alice", "--role", "analyst"]) == 0
    assert seen == {"username": "alice", "role": "analyst", "password": "prompted-secret-9"}
    assert "prompted-secret-9" not in capsys.readouterr().out  # never echoed


def test_cli_reports_errors_as_nonzero_exit(monkeypatch, capsys):
    monkeypatch.setattr(
        users_service, "create_user", lambda *_a: (_ for _ in ()).throw(ValueError("bad input"))
    )
    monkeypatch.setattr("nexus.api.user_admin.getpass.getpass", lambda _p: "whatever-long")
    assert user_admin_main(["create-user", "alice", "--role", "admin"]) == 1
    assert "error: bad input" in capsys.readouterr().err


def test_cli_list_users_prints_roles_but_never_hashes(monkeypatch, capsys):
    monkeypatch.setattr(
        users_service,
        "list_users",
        lambda: [{"username": "alice", "role": "admin", "created_at": "2026-12-18T00:00:00"}],
    )
    assert user_admin_main(["list-users"]) == 0
    out = capsys.readouterr().out
    assert "alice" in out and "admin" in out
    assert "scrypt" not in out


def test_auth_module_reexports_require_token_unchanged():
    # the Task-7.2 primitive the foundation tests pin still exists untouched
    from nexus.api.core import security

    assert auth_core.require_token is security.require_token
