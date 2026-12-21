"""Guards for the Phase-8 LLM provider layer (Task 8.2, ADR-040).

This environment has no LLM credentials, so the offline provider is the one
that actually runs in production here; the HTTP provider is exercised through
``httpx.MockTransport``, which runs the real request-building and parsing
code with no socket ever opened.

  1. offline provider: fixed notice, prompt-independent, never an answer;
  2. factory: key presence selects the provider, key-without-model fails loud;
  3. HTTP provider: exact request contract, parsing, and error paths;
  4. settings: defaults, whitespace, and SecretStr never rendered.
"""

from __future__ import annotations

import json

import httpx
import pytest

from nexus.ai import (
    OFFLINE_NOTICE,
    LLMConfigurationError,
    LLMError,
    LLMProvider,
    LLMResponse,
    LLMSettings,
    OfflineLLMProvider,
    OpenAIProvider,
    get_llm_provider,
    get_settings,
)

KEY = "sk-unit-test-key-1234567890"
BASE = "https://llm.test/v1"


@pytest.fixture(autouse=True)
def _fresh_caches():
    """Environment changes must be visible to both cached singletons."""
    get_settings.cache_clear()
    get_llm_provider.cache_clear()
    yield
    get_settings.cache_clear()
    get_llm_provider.cache_clear()


def _provider(handler, *, base_url: str = BASE) -> OpenAIProvider:
    return OpenAIProvider(
        api_key=KEY, model="unit-model", base_url=base_url,
        transport=httpx.MockTransport(handler),
    )


# ---------------------------------------------------------- offline provider


def test_offline_provider_returns_the_pinned_notice() -> None:
    response = OfflineLLMProvider().complete(system="sys", user="usr")
    assert response == LLMResponse(
        text=OFFLINE_NOTICE, provider="offline", model="none"
    )
    # pinned verbatim: this string is the honesty contract
    assert OFFLINE_NOTICE == (
        "No language model is configured, so NEXUS did not generate an answer. "
        "Set NEXUS_LLM_API_KEY (and NEXUS_LLM_MODEL) to enable live generation; "
        "the offline provider never invents text."
    )
    assert "NEXUS_LLM_API_KEY" in response.text  # tells the operator how to enable


def test_offline_provider_ignores_the_prompt() -> None:
    """Deterministic: identical output whatever it is asked."""
    provider = OfflineLLMProvider()
    first = provider.complete(system="a", user="how much revenue?")
    second = provider.complete(system="b", user="unrelated")
    assert first.text == second.text == OFFLINE_NOTICE


def test_offline_provider_satisfies_the_protocol() -> None:
    provider: LLMProvider = OfflineLLMProvider()
    assert isinstance(provider, LLMProvider)
    assert (provider.name, provider.model) == ("offline", "none")


# ------------------------------------------------------------------- factory


def test_factory_defaults_to_offline_without_a_key(monkeypatch) -> None:
    monkeypatch.delenv("NEXUS_LLM_API_KEY", raising=False)
    assert isinstance(get_llm_provider(), OfflineLLMProvider)


def test_factory_is_cached() -> None:
    assert get_llm_provider() is get_llm_provider()


def test_factory_selects_the_http_provider_when_a_key_is_set(monkeypatch) -> None:
    monkeypatch.setenv("NEXUS_LLM_API_KEY", KEY)
    monkeypatch.setenv("NEXUS_LLM_MODEL", "unit-model")
    provider = get_llm_provider()
    assert isinstance(provider, OpenAIProvider)
    assert provider.model == "unit-model"
    assert provider.name == "openai-compatible"


def test_factory_fails_loud_when_a_key_has_no_model(monkeypatch) -> None:
    """A half-configured secret must not silently degrade to offline."""
    monkeypatch.setenv("NEXUS_LLM_API_KEY", KEY)
    monkeypatch.delenv("NEXUS_LLM_MODEL", raising=False)
    with pytest.raises(LLMConfigurationError, match="NEXUS_LLM_MODEL"):
        get_llm_provider()


# ------------------------------------------------------------- HTTP provider


def test_http_provider_posts_the_chat_contract() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    # trailing slash in the configured base URL must not double up
    provider = _provider(handler, base_url=f"{BASE}/")
    response = provider.complete(system="sys", user="usr")
    assert response == LLMResponse(
        text="ok", provider="openai-compatible", model="unit-model"
    )
    assert captured["url"] == f"{BASE}/chat/completions"
    assert captured["auth"] == f"Bearer {KEY}"
    assert captured["body"]["model"] == "unit-model"
    assert captured["body"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert captured["body"]["temperature"] == 0


def test_http_error_quotes_the_status_but_never_the_key() -> None:
    provider = _provider(
        lambda request: httpx.Response(401, text="invalid api key provided")
    )
    with pytest.raises(LLMError) as excinfo:
        provider.complete(system="s", user="u")
    message = str(excinfo.value)
    assert "401" in message
    assert KEY not in message


def test_transport_failure_is_wrapped_and_never_leaks_the_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = _provider(handler)
    with pytest.raises(LLMError) as excinfo:
        provider.complete(system="s", user="u")
    assert "ConnectError" in str(excinfo.value)
    assert KEY not in str(excinfo.value)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {"content": "   "}}]},
    ],
    ids=["no-choices", "empty-choices", "blank-content"],
)
def test_malformed_body_is_rejected(body) -> None:
    provider = _provider(lambda request, body=body: httpx.Response(200, json=body))
    with pytest.raises(LLMError):
        provider.complete(system="s", user="u")


def test_http_provider_refuses_an_empty_key() -> None:
    with pytest.raises(LLMConfigurationError, match="api_key"):
        OpenAIProvider(api_key="  ", model="m", base_url=BASE)


# ------------------------------------------------------------------ settings


def test_settings_defaults_without_an_env_file() -> None:
    settings = LLMSettings(_env_file=None)
    assert settings.has_api_key is False
    assert settings.nexus_llm_model == ""
    assert settings.nexus_llm_base_url == "https://api.openai.com/v1"


def test_settings_count_whitespace_only_key_as_unconfigured() -> None:
    assert LLMSettings(_env_file=None, nexus_llm_api_key="   ").has_api_key is False
    assert LLMSettings(_env_file=None, nexus_llm_api_key=KEY).has_api_key is True


def test_settings_never_render_the_api_key() -> None:
    settings = LLMSettings(_env_file=None, nexus_llm_api_key=KEY)
    assert KEY not in repr(settings)
    assert KEY not in str(settings.nexus_llm_api_key)
    assert "**********" in str(settings.nexus_llm_api_key)


def test_response_dict_carries_the_disclosure_fields() -> None:
    assert OfflineLLMProvider().complete(system="s", user="u").as_dict() == {
        "text": OFFLINE_NOTICE,
        "provider": "offline",
        "model": "none",
    }
