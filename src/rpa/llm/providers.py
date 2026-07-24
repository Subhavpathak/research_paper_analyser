"""Concrete providers.

SDKs are imported lazily inside each class so that installing one provider is
enough to run the system — you do not need an OpenAI package to use Claude.
"""

from __future__ import annotations

import re
from typing import Any

from ..config import DEFAULT_MODELS, Settings
from ..errors import ConfigError, LLMFatalError, LLMTransientError
from .base import BaseLLM, LLMResponse
from .mock_script import DEFAULT_SCRIPT

# Substrings that mark a provider error as retryable.
_TRANSIENT_MARKERS = (
    "rate limit",
    "rate_limit",
    "429",
    "overloaded",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "503",
    "502",
    "500",
    "internal server error",
    "connection",
    "unavailable",
    "resource has been exhausted",
)


def _classify(exc: Exception) -> Exception:
    """Map an arbitrary SDK exception onto our transient/fatal split."""
    text = f"{type(exc).__name__}: {exc}".lower()
    status = getattr(exc, "status_code", None)
    if status in {408, 409, 429, 500, 502, 503, 504}:
        return LLMTransientError(str(exc))
    if any(marker in text for marker in _TRANSIENT_MARKERS):
        return LLMTransientError(str(exc))
    return LLMFatalError(str(exc))


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


class AnthropicLLM(BaseLLM):
    """Claude via the official ``anthropic`` SDK.

    JSON mode is achieved with an assistant prefill (``{``), which is the
    documented way to force Claude straight into a JSON object.
    """

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                "The 'anthropic' package is required for provider=anthropic. "
                "Install it with: pip install anthropic"
            ) from exc
        self._client = Anthropic(api_key=api_key, timeout=self.timeout, max_retries=0)

    def _call(self, system: str, user: str, *, json_mode: bool, max_tokens: int) -> LLMResponse:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        if json_mode:
            messages.append({"role": "assistant", "content": "{"})
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=self.temperature,
                system=system,
                messages=messages,
            )
        except Exception as exc:
            raise _classify(exc) from exc

        text = "".join(block.text for block in response.content if block.type == "text")
        if json_mode:
            text = "{" + text  # put the prefill back so the JSON is complete
        usage = getattr(response, "usage", None)
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


class OpenAILLM(BaseLLM):
    """GPT models via the official ``openai`` SDK (chat completions + JSON mode)."""

    #: Override in a subclass to point at an OpenAI-compatible endpoint.
    base_url: str | None = None

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                "The 'openai' package is required for this provider. "
                "Install it with: pip install openai"
            ) from exc
        self._client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=0,
        )

    def _call(self, system: str, user: str, *, json_mode: bool, max_tokens: int) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise _classify(exc) from exc

        usage = getattr(response, "usage", None)
        return LLMResponse(
            text=response.choices[0].message.content or "",
            model=self.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


class GroqLLM(OpenAILLM):
    """Groq via its OpenAI-compatible endpoint.

    Groq serves open-weight models (Llama, Qwen, GPT-OSS) on custom silicon, so
    it is very fast and very cheap — a good fit for a review loop that makes
    nine or more calls per paper. The wire format is OpenAI's, so the only
    difference is the base URL.

    Note the free tier's tokens-per-minute cap: lower ``CONTEXT_TOKEN_BUDGET``
    if you see 429s on long papers.
    """

    base_url = "https://api.groq.com/openai/v1"


# ---------------------------------------------------------------------------
# Google Gemini
# ---------------------------------------------------------------------------


class GeminiLLM(BaseLLM):
    """Gemini via the ``google-genai`` SDK."""

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                "The 'google-genai' package is required for provider=gemini. "
                "Install it with: pip install google-genai"
            ) from exc
        self._genai = genai
        self._client = genai.Client(api_key=api_key)

    def _call(self, system: str, user: str, *, json_mode: bool, max_tokens: int) -> LLMResponse:
        config: dict[str, Any] = {
            "system_instruction": system,
            "temperature": self.temperature,
            "max_output_tokens": max_tokens,
        }
        if json_mode:
            config["response_mime_type"] = "application/json"
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=user, config=config
            )
        except Exception as exc:
            raise _classify(exc) from exc

        usage = getattr(response, "usage_metadata", None)
        return LLMResponse(
            text=getattr(response, "text", "") or "",
            model=self.model,
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
        )


# ---------------------------------------------------------------------------
# Mock (offline)
# ---------------------------------------------------------------------------


class MockLLM(BaseLLM):
    """Deterministic, offline provider.

    Used by the test-suite and by ``--provider mock``, which lets a reviewer
    exercise the *entire* graph — including the retry loop — without an API key
    and without spending a cent.  Replies are chosen by the caller's ``tag``.
    """

    def __init__(self, script: dict[str, list[str]] | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("model", DEFAULT_MODELS["mock"])
        super().__init__(**kwargs)
        self.script: dict[str, list[str]] = script or {}
        self.calls: list[tuple[str, str]] = []  # (tag, user prompt)
        self._counters: dict[str, int] = {}

    def _call(self, system: str, user: str, *, json_mode: bool, max_tokens: int) -> LLMResponse:
        tag = self._current_tag
        self.calls.append((tag, user))
        index = self._counters.get(tag, 0)
        self._counters[tag] = index + 1
        replies = self.script.get(tag) or DEFAULT_SCRIPT.get(tag) or ['{"note": "mock"}']
        # The last scripted reply repeats, so a one-element script is a constant.
        text = replies[min(index, len(replies) - 1)]
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=max(1, len(user) // 4),
            output_tokens=max(1, len(text) // 4),
        )

    # ``BaseLLM.complete`` owns the tag; stash it so ``_call`` can see it.
    _current_tag: str = "llm"

    def complete(self, system: str, user: str, *, tag: str = "llm", **kwargs: Any) -> LLMResponse:
        self._current_tag = tag
        return super().complete(system, user, tag=tag, **kwargs)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_llm(settings: Settings) -> BaseLLM:
    """Instantiate the provider named in ``settings``."""
    common = dict(
        model=settings.model or DEFAULT_MODELS[settings.provider],
        temperature=settings.temperature,
        max_output_tokens=settings.max_output_tokens,
        timeout=settings.request_timeout,
        max_retries=settings.max_api_retries,
        requests_per_minute=settings.requests_per_minute,
    )
    provider = settings.provider
    if provider == "anthropic":
        return AnthropicLLM(api_key=settings.api_key, **common)
    if provider == "openai":
        return OpenAILLM(api_key=settings.api_key, **common)
    if provider == "gemini":
        return GeminiLLM(api_key=settings.api_key, **common)
    if provider == "groq":
        return GroqLLM(api_key=settings.api_key, **common)
    if provider == "mock":
        return MockLLM(**common)
    raise ConfigError(f"Unsupported provider: {provider}")


def redact(text: str) -> str:
    """Strip anything that looks like an API key before it reaches a log."""
    return re.sub(r"(sk-[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{10,})", "***redacted***", text)
