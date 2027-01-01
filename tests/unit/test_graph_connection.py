"""Phase-9 runtime guards (Task 9.2, ADR-046): settings, driver, fail-loud.

Unit layer: no daemon required — the driver factory and ping are exercised
through fakes, so the contract (URI/auth/timeout wiring, secret masking,
error mapping, cache semantics) is pinned even with Docker stopped. The live
path lives in ``tests/integration/test_graph_connection.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import nexus.graph
from nexus.graph import connection
from nexus.graph.config import Neo4jSettings, get_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = REPO_ROOT / ".env.example"
COMPOSE = REPO_ROOT / "docker-compose.yml"

NEO4J_VARS = ("NEXUS_NEO4J_URI", "NEXUS_NEO4J_USER", "NEXUS_NEO4J_PASSWORD")


def _settings(**overrides: str) -> Neo4jSettings:
    """Settings with no .env file and only the overrides given."""
    return Neo4jSettings(_env_file=None, **overrides)


class _FakeResult:
    def __init__(self, record: dict | None) -> None:
        self._record = record

    def single(self) -> dict | None:
        return self._record


class _FakeSession:
    def __init__(self, record: dict | None = None, error: Exception | None = None):
        self.record = record
        self.error = error
        self.queries: list[str] = []

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def run(self, query: str) -> _FakeResult:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return _FakeResult(self.record)


class _FakeDriver:
    def __init__(
        self,
        verify_error: Exception | None = None,
        record: dict | None = None,
        run_error: Exception | None = None,
    ):
        self.verify_error = verify_error
        self.session_obj = _FakeSession(record=record, error=run_error)
        self.closed = False
        self.sessions: list[_FakeSession] = []

    def verify_connectivity(self) -> None:
        if self.verify_error is not None:
            raise self.verify_error

    def session(self, database: str | None = None) -> _FakeSession:
        self.sessions.append(self.session_obj)
        return self.session_obj

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ambient env and the singletons must not leak between tests."""
    for var in NEO4J_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    _clear_driver_cache()
    yield
    get_settings.cache_clear()
    _clear_driver_cache()


def _clear_driver_cache() -> None:
    """Clear the driver cache if it is still the real lru_wrapped function.

    Tests that monkeypatch ``connection.get_driver`` leave a plain lambda in
    place until *their* monkeypatch finalizes — which happens after this
    fixture's teardown (dependency order) — so the attribute may not be a
    cache at that moment.
    """
    clearer = getattr(connection.get_driver, "cache_clear", None)
    if clearer is not None:
        clearer()


def test_settings_defaults_match_env_example_and_compose() -> None:
    """The three defaults are declared identically in .env.example, the
    compose file and the settings class — a stock checkout just works."""
    example = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if line.startswith(NEO4J_VARS)
    }
    assert set(example) == set(NEO4J_VARS)
    defaults = _settings()
    assert defaults.nexus_neo4j_uri == example["NEXUS_NEO4J_URI"]
    assert defaults.nexus_neo4j_user == example["NEXUS_NEO4J_USER"]
    assert defaults.nexus_neo4j_password.get_secret_value() == example["NEXUS_NEO4J_PASSWORD"]
    # the compose file agrees: same auth default, same bolt port as the URI
    compose = COMPOSE.read_text(encoding="utf-8")
    assert "${NEXUS_NEO4J_PASSWORD:-change_me}" in compose
    assert "7687:7687" in compose
    assert "image: neo4j:5.26.35" in compose  # 5.x LTS line, pinned not floating


def test_settings_read_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEXUS_NEO4J_URI", "bolt://db.internal:7687")
    monkeypatch.setenv("NEXUS_NEO4J_USER", "builder")
    monkeypatch.setenv("NEXUS_NEO4J_PASSWORD", "s3cret")
    settings = _settings()
    assert settings.nexus_neo4j_uri == "bolt://db.internal:7687"
    assert settings.auth == ("builder", "s3cret")


def test_password_is_masked_and_auth_is_the_only_reader() -> None:
    settings = _settings()
    assert "change_me" not in repr(settings)
    assert "change_me" not in str(settings)
    assert settings.nexus_neo4j_password.__class__.__name__ == "SecretStr"
    assert settings.auth == ("neo4j", "change_me")


def test_driver_factory_wires_uri_auth_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    created: dict[str, object] = {}

    def fake_driver(uri: str, auth: tuple[str, str], connection_timeout: float) -> _FakeDriver:
        created.update(uri=uri, auth=auth, timeout=connection_timeout)
        return _FakeDriver()

    monkeypatch.setattr(connection.GraphDatabase, "driver", fake_driver)
    driver = connection.get_driver()
    assert created == {
        "uri": "bolt://localhost:7687",
        "auth": ("neo4j", "change_me"),
        "timeout": connection.CONNECT_TIMEOUT_SECONDS,
    }
    assert connection.CONNECT_TIMEOUT_SECONDS == 5.0
    # cached: a second call builds nothing new
    assert connection.get_driver() is driver
    assert connection.get_driver.cache_info().currsize == 1


def test_unreachable_server_fails_loud_without_the_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_driver(uri: str, auth: tuple[str, str], connection_timeout: float) -> _FakeDriver:
        return _FakeDriver(verify_error=OSError("connection refused"))

    monkeypatch.setattr(connection.GraphDatabase, "driver", fake_driver)
    with pytest.raises(connection.GraphConnectionError) as caught:
        connection.get_driver()
    message = str(caught.value)
    assert "bolt://localhost:7687" in message
    assert "OSError" in message
    assert "change_me" not in message  # Rule 6: no credential in any error
    # a failed attempt is not cached — the next call retries
    assert connection.get_driver.cache_info().currsize == 0


def test_ping_runs_return_one_through_the_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeDriver(record={"ok": 1})
    monkeypatch.setattr(connection, "get_driver", lambda: fake)
    assert connection.ping() == 1
    assert fake.sessions[0].queries == ["RETURN 1 AS ok"]


def test_ping_maps_session_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeDriver(run_error=RuntimeError("server said no"))
    monkeypatch.setattr(connection, "get_driver", lambda: fake)
    with pytest.raises(connection.GraphConnectionError) as caught:
        connection.ping()
    assert "RuntimeError" in str(caught.value)
    assert "change_me" not in str(caught.value)


def test_ping_rejects_an_unexpected_result(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeDriver(record={"ok": 2})
    monkeypatch.setattr(connection, "get_driver", lambda: fake)
    with pytest.raises(connection.GraphConnectionError):
        connection.ping()


def test_close_driver_clears_the_cache_and_never_opens_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # nothing cached: close is a no-op and must not create a driver
    connection.close_driver()
    assert connection.get_driver.cache_info().currsize == 0

    fake = _FakeDriver(record={"ok": 1})
    monkeypatch.setattr(connection.GraphDatabase, "driver", lambda *a, **k: fake)
    connection.get_driver()
    connection.close_driver()
    assert fake.closed is True
    assert connection.get_driver.cache_info().currsize == 0


def test_facade_exports_the_runtime_surface() -> None:
    assert set(nexus.graph.__all__) == {
        "CONNECT_TIMEOUT_SECONDS",
        "DEFAULT_LIMIT",
        "GraphConnectionError",
        "GraphExecutionError",
        "GraphGuardError",
        "GraphQueryError",
        "GraphResult",
        "MAX_ROWS",
        "NODE_LABELS",
        "Neo4jSettings",
        "REL_TYPES",
        "build_graph",
        "close_driver",
        "get_driver",
        "get_node",
        "get_settings",
        "graph_stats",
        "list_nodes",
        "neighbours",
        "ping",
        "run_cypher",
        "shortest_path",
    }
    for name in nexus.graph.__all__:
        assert hasattr(nexus.graph, name), name
    doc = nexus.graph.__doc__ or ""
    assert "Phase 9" in doc and "ADR-046" in doc
