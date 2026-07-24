"""Central runtime configuration.

Every tunable knob of the pipeline lives here so that the agents, the graph and
the two front-ends (CLI + Streamlit) all read from one place.  Values come from
environment variables (loaded from a local ``.env`` when present) and can be
overridden per-run by CLI flags or UI widgets.

Secrets are *never* hard-coded: API keys are read from the environment only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Literal

from dotenv import load_dotenv

load_dotenv()  # no-op when .env is absent (e.g. in CI or Docker with real env)

Provider = Literal["anthropic", "openai", "gemini", "groq", "mock"]

#: Sensible, cheap defaults per provider (all are the small/fast tier models the
#: assignment brief recommends for cost control).
DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "mock": "mock-1",
}

#: Environment variable that holds the API key for each provider.
API_KEY_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
    "mock": "",
}


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env_str(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable settings object passed down to every component."""

    # ----- LLM -----------------------------------------------------------
    provider: Provider = "anthropic"
    model: str = ""
    temperature: float = 0.2
    max_output_tokens: int = 2000
    request_timeout: int = 120
    #: Client-side throttle so we never trip provider rate limits.
    requests_per_minute: int = 30
    #: Transport-level retries for 429/5xx/timeouts (exponential backoff).
    max_api_retries: int = 4

    # ----- Quality control ----------------------------------------------
    #: Review score (1-10) an agent output must reach to be approved.
    quality_threshold: float = 7.0
    #: Extra generation attempts allowed per agent after the first one.
    max_retries: int = 2

    # ----- Context management -------------------------------------------
    #: Approximate token budget handed to a single agent call.
    context_token_budget: int = 12000
    #: Hard ceiling on characters kept from a paper (protects against 200-page PDFs).
    max_paper_chars: int = 400_000
    #: Papers longer than the budget are condensed chunk-by-chunk first.
    condense_chunk_tokens: int = 6000

    # ----- Behaviour ------------------------------------------------------
    #: Continue with the best-scoring draft when retries are exhausted
    #: instead of failing the whole run.
    accept_best_effort: bool = True
    #: Insights agent is a bonus stage; can be switched off.
    enable_insights: bool = True

    # ----- I/O ------------------------------------------------------------
    output_dir: str = "output"
    log_dir: str = "logs"
    log_level: str = "INFO"

    api_key: str = field(default="", repr=False)

    # ------------------------------------------------------------------
    @classmethod
    def from_env(cls) -> Settings:
        provider: Provider = _env_str("LLM_PROVIDER", "anthropic").lower()  # type: ignore[assignment]
        if provider not in DEFAULT_MODELS:
            raise ValueError(
                f"Unknown LLM_PROVIDER {provider!r}. "
                f"Expected one of: {', '.join(DEFAULT_MODELS)}"
            )
        return cls(
            provider=provider,
            model=_env_str("LLM_MODEL", DEFAULT_MODELS[provider]),
            temperature=_env_float("LLM_TEMPERATURE", 0.2),
            max_output_tokens=_env_int("LLM_MAX_OUTPUT_TOKENS", 2000),
            request_timeout=_env_int("LLM_TIMEOUT_SECONDS", 120),
            requests_per_minute=_env_int("LLM_REQUESTS_PER_MINUTE", 30),
            max_api_retries=_env_int("LLM_MAX_API_RETRIES", 4),
            quality_threshold=_env_float("QUALITY_THRESHOLD", 7.0),
            max_retries=_env_int("MAX_RETRIES_PER_AGENT", 2),
            context_token_budget=_env_int("CONTEXT_TOKEN_BUDGET", 12000),
            max_paper_chars=_env_int("MAX_PAPER_CHARS", 400_000),
            condense_chunk_tokens=_env_int("CONDENSE_CHUNK_TOKENS", 6000),
            accept_best_effort=_env_bool("ACCEPT_BEST_EFFORT", True),
            enable_insights=_env_bool("ENABLE_INSIGHTS", True),
            output_dir=_env_str("OUTPUT_DIR", "output"),
            log_dir=_env_str("LOG_DIR", "logs"),
            log_level=_env_str("LOG_LEVEL", "INFO"),
            api_key=os.getenv(API_KEY_ENV.get(provider, ""), "") or "",
        )

    # ------------------------------------------------------------------
    def with_overrides(self, **kwargs) -> Settings:
        """Return a copy with non-``None`` overrides applied.

        Used by the CLI and the Streamlit sidebar, which pass ``None`` for any
        option the user did not explicitly set.
        """
        clean = {k: v for k, v in kwargs.items() if v is not None}
        if "provider" in clean and "model" not in clean:
            # Switching provider without naming a model → use that provider's default.
            if self.model == DEFAULT_MODELS.get(self.provider):
                clean["model"] = DEFAULT_MODELS[clean["provider"]]
        if "provider" in clean and "api_key" not in clean:
            env_name = API_KEY_ENV.get(clean["provider"], "")
            clean["api_key"] = os.getenv(env_name, "") if env_name else ""
        return replace(self, **clean)

    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Fail fast with an actionable message before any work is done."""
        if self.provider != "mock" and not self.api_key:
            env_name = API_KEY_ENV[self.provider]
            raise RuntimeError(
                f"No API key found for provider '{self.provider}'. "
                f"Set {env_name} in your environment or .env file "
                f"(copy .env.example to .env), or run with --provider mock "
                f"for an offline dry run."
            )
        if not 1 <= self.quality_threshold <= 10:
            raise ValueError("QUALITY_THRESHOLD must be between 1 and 10.")
        if self.max_retries < 0:
            raise ValueError("MAX_RETRIES_PER_AGENT cannot be negative.")
