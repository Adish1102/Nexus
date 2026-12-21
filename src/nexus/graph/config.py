"""Neo4j connection settings for the NEXUS graph layer (Task 9.2, ADR-046).

Reads the three ``NEXUS_NEO4J_*`` variables that ``.env.example`` declares
(Phase-0 preparation). The password is a ``SecretStr`` so no ``repr()`` or
log line can render it — the ADR-040 lesson applied at first opportunity,
rather than the plain-string password of the older ``DatabaseSettings``.

Defaults match the compose file and ``.env.example`` exactly (a guard pins
that), so a stock checkout with `docker compose up -d neo4j` connects with
zero configuration.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Neo4jSettings(BaseSettings):
    """NEXUS_NEO4J_* environment variables (or .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    nexus_neo4j_uri: str = "bolt://localhost:7687"
    nexus_neo4j_user: str = "neo4j"
    nexus_neo4j_password: SecretStr = SecretStr("change_me")

    @property
    def auth(self) -> tuple[str, str]:
        """(user, password) for the driver — the only place the secret is read."""
        return self.nexus_neo4j_user, self.nexus_neo4j_password.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Neo4jSettings:
    """Cached settings singleton (env is immutable per process)."""
    return Neo4jSettings()
