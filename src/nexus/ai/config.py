"""LLM settings for the NEXUS AI layer (Task 8.2, ADR-040).

Reads the three ``NEXUS_LLM_*`` variables that ``.env.example`` declares.
The API key is a ``SecretStr`` so no ``repr()``/log line can render it, and
nothing in this module ever prints its value.

No setting here selects a provider: the *presence of the key* does that
(``nexus.ai.providers.get_llm_provider``), so an unconfigured deployment
falls back to the offline provider with no extra flag to forget to set.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    """NEXUS_LLM_* environment variables (or .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Empty = no live model configured -> the offline provider is used.
    nexus_llm_api_key: SecretStr = SecretStr("")
    # Required whenever a key is set (the factory fails loud otherwise).
    nexus_llm_model: str = ""
    # Any OpenAI-compatible endpoint (…/v1). Only consulted when a key exists.
    nexus_llm_base_url: str = "https://api.openai.com/v1"

    @property
    def has_api_key(self) -> bool:
        """True when a non-blank key is configured (whitespace does not count)."""
        return bool(self.nexus_llm_api_key.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> LLMSettings:
    """Cached settings singleton (env is immutable per process)."""
    return LLMSettings()
