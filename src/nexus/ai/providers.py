"""LLM providers for the NEXUS AI layer (Task 8.2, ADR-040).

One interface, two implementations:

* ``OfflineLLMProvider`` — the default when ``NEXUS_LLM_API_KEY`` is unset.
  It makes no network call and **never invents text**: it returns a fixed,
  clearly-worded notice, so a deployment without credentials still runs
  end-to-end and honestly reports that no model answered.
* ``OpenAIProvider`` — an OpenAI-compatible ``POST {base}/chat/completions``
  client built on ``httpx`` (already a dependency, so no new package),
  selected automatically as soon as a key is configured.

Every response carries ``provider`` and ``model``, so the API payload, the UI
and the tests can all disclose which one produced the text — the same
honesty rule the rest of the platform follows.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, runtime_checkable

import httpx

from nexus.ai.config import get_settings

#: Returned verbatim by the offline provider. It is a statement about the
#: absence of a model, not an answer, so it can never be mistaken for one.
OFFLINE_NOTICE = (
    "No language model is configured, so NEXUS did not generate an answer. "
    "Set NEXUS_LLM_API_KEY (and NEXUS_LLM_MODEL) to enable live generation; "
    "the offline provider never invents text."
)


class LLMError(RuntimeError):
    """The upstream LLM call failed (status/body quoted, never the key)."""


class LLMConfigurationError(LLMError):
    """The LLM configuration is inconsistent (e.g. key without a model)."""


@dataclass(frozen=True)
class LLMResponse:
    """Generated text plus the identity of what generated it."""

    text: str
    provider: str
    model: str

    def as_dict(self) -> dict[str, str]:
        """Shape used by API payloads and committed artefacts."""
        return {"text": self.text, "provider": self.provider, "model": self.model}


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal chat interface both providers satisfy."""

    name: str
    model: str

    def complete(self, *, system: str, user: str) -> LLMResponse: ...


class OfflineLLMProvider:
    """Deterministic, network-free provider (the default; ADR-040)."""

    name = "offline"
    model = "none"

    def complete(self, *, system: str, user: str) -> LLMResponse:
        """Return the fixed notice.

        ``system``/``user`` are deliberately unused: if the output varied
        with the prompt, a caller could mistake a deterministic echo for
        generated content.
        """
        return LLMResponse(text=OFFLINE_NOTICE, provider=self.name, model=self.model)


class OpenAIProvider:
    """OpenAI-compatible chat-completions client over httpx."""

    name = "openai-compatible"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise LLMConfigurationError("api_key must not be empty")
        if not model.strip():
            raise LLMConfigurationError(
                "NEXUS_LLM_MODEL must be set when NEXUS_LLM_API_KEY is set"
            )
        self._api_key = api_key
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # Injected by tests (httpx.MockTransport) so the real request-building
        # and parsing code runs without a socket ever being opened.
        self._transport = transport

    def complete(self, *, system: str, user: str) -> LLMResponse:
        """Call ``/chat/completions`` and return the parsed text."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
        except httpx.HTTPError as exc:
            # Only the exception class is quoted: an httpx message can carry
            # the request URL/headers, so it must never be forwarded verbatim.
            raise LLMError(f"LLM request failed ({exc.__class__.__name__})") from exc
        if response.status_code != 200:
            raise LLMError(
                f"LLM returned HTTP {response.status_code}: {response.text[:300]}"
            )
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> LLMResponse:
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                "LLM response is missing choices[0].message.content"
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM returned empty content")
        return LLMResponse(text=content, provider=self.name, model=self.model)


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Offline unless a key is configured (ADR-040).

    Cached like the settings singletons. Tests clear it with
    ``get_llm_provider.cache_clear()`` after changing the environment.
    """
    settings = get_settings()
    if not settings.has_api_key:
        return OfflineLLMProvider()
    return OpenAIProvider(
        api_key=settings.nexus_llm_api_key.get_secret_value(),
        model=settings.nexus_llm_model,
        base_url=settings.nexus_llm_base_url,
    )
