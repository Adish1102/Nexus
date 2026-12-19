"""Application settings for the NEXUS API (Task 7.2).

Reads the environment variables that `.env.example` already declares but no
code consumed before this task: NEXUS_ENV, NEXUS_LOG_LEVEL, NEXUS_API_PORT,
plus NEXUS_CORS_ORIGINS (applied in Task 7.6).

Deliberately does NOT hold secrets: the bearer token check
(`core.security.require_token`) reads NEXUS_API_TOKEN live from the
environment on every request so tests can toggle it with monkeypatch and an
operator can rotate it without restarting the process.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """NEXUS_* environment variables (or .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    nexus_env: str = "development"
    nexus_log_level: str = "INFO"
    nexus_api_port: int = Field(default=8000, ge=1, le=65535)
    # Comma-separated explicit origins for the Vite dev server (Task 7.6).
    # Empty = CORS middleware not applied (production is same-origin).
    nexus_cors_origins: str = ""


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Cached settings singleton (env is immutable per process)."""
    return AppSettings()


def cors_origin_list(raw: str | None = None) -> list[str]:
    """Parse the comma-separated origins setting into a clean list."""
    value = get_settings().nexus_cors_origins if raw is None else raw
    return [o.strip() for o in value.split(",") if o.strip()]
