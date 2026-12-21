"""Neo4j driver factory for the NEXUS graph layer (Task 9.2, ADR-046).

One cached driver per process, a bounded connect timeout, and a ``ping()``
health probe the API and tests can call. Fail loud: every connection problem
becomes ``GraphConnectionError`` whose message quotes the URI and the
driver's exception class only — never credentials, never the query.

The driver is created lazily and *verified* on first use, so an unreachable
server surfaces as one actionable error at the call site instead of a
mysterious timeout later; a failed creation is not cached, so the next call
retries (the container may simply still be starting).
"""

from __future__ import annotations

from functools import lru_cache

from neo4j import Driver, GraphDatabase

from nexus.graph.config import get_settings

#: Fail fast: a health probe or request should never hang on a dead container.
CONNECT_TIMEOUT_SECONDS = 5.0


class GraphConnectionError(RuntimeError):
    """Neo4j unreachable or refused the credentials (fail loud, no secret)."""


def _describe(uri: str, exc: Exception) -> str:
    """One loud, secret-free message for any driver-level failure."""
    return f"Neo4j unreachable at {uri} ({type(exc).__name__})"


@lru_cache(maxsize=1)
def get_driver() -> Driver:
    """Cached, connectivity-verified driver singleton.

    ``lru_cache`` does not store exceptions: a failed attempt simply means
    the next call tries again (bounded by ``CONNECT_TIMEOUT_SECONDS``).
    """
    settings = get_settings()
    try:
        driver = GraphDatabase.driver(
            settings.nexus_neo4j_uri,
            auth=settings.auth,
            connection_timeout=CONNECT_TIMEOUT_SECONDS,
        )
        driver.verify_connectivity()
    except Exception as exc:  # every driver/OS error maps to one loud type
        raise GraphConnectionError(_describe(settings.nexus_neo4j_uri, exc)) from exc
    return driver


def ping() -> int:
    """Run ``RETURN 1`` against the server; return 1 when it answers.

    Raises ``GraphConnectionError`` when the server is unreachable or the
    query fails — callers map that to an actionable status (the analytics
    service pattern), never to a silent ``False``.
    """
    settings = get_settings()
    try:
        driver = get_driver()
        with driver.session(database="neo4j") as session:
            record = session.run("RETURN 1 AS ok").single()
    except GraphConnectionError:
        raise  # already the loud, secret-free type — pass it through
    except Exception as exc:  # driver/OS errors all map to one loud type
        raise GraphConnectionError(_describe(settings.nexus_neo4j_uri, exc)) from exc
    if record is None or record["ok"] != 1:
        raise GraphConnectionError(
            _describe(settings.nexus_neo4j_uri, ValueError("unexpected ping result"))
        )
    return 1


def close_driver() -> None:
    """Close the cached driver (app shutdown / test teardown) and forget it.

    A closed driver is unusable, so the cache is cleared in the same call —
    the next ``get_driver()`` builds a fresh one. No-op when nothing was
    ever created (never opens a connection just to close it).
    """
    if get_driver.cache_info().currsize == 0:
        return
    get_driver().close()
    get_driver.cache_clear()
