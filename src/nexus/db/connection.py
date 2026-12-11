"""SQLAlchemy engine factory for the NEXUS PostgreSQL warehouse.

Reads connection settings from environment / .env (pydantic-settings).
Two engines: normal (ETL, API) and read-only (Phase 8 Text-to-SQL).
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


class DatabaseSettings(BaseSettings):
    """NEXUS_DB_* environment variables (or .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    nexus_db_host: str = "localhost"
    nexus_db_port: int = 5432
    nexus_db_name: str = "nexus"
    nexus_db_user: str = "nexus_admin"
    nexus_db_password: str = ""
    nexus_db_ro_user: str = "nexus_readonly"
    nexus_db_ro_password: str = ""


@lru_cache(maxsize=1)
def get_settings() -> DatabaseSettings:
    """Cached settings singleton (env is immutable per process)."""
    return DatabaseSettings()


def _url(user: str, password: str, settings: DatabaseSettings) -> str:
    return (
        f"postgresql+psycopg://{user}:{password}"
        f"@{settings.nexus_db_host}:{settings.nexus_db_port}/{settings.nexus_db_name}"
    )


def get_engine() -> Engine:
    """Read-write engine for ETL and application services."""
    s = get_settings()
    return create_engine(_url(s.nexus_db_user, s.nexus_db_password, s), pool_pre_ping=True)


def get_readonly_engine() -> Engine:
    """Read-only engine — used by AI analyst (Phase 8) and BI queries."""
    s = get_settings()
    return create_engine(
        _url(s.nexus_db_ro_user, s.nexus_db_ro_password, s), pool_pre_ping=True
    )
