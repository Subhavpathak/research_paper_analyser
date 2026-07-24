"""Provider-agnostic LLM interface.

The rest of the codebase only ever sees :class:`BaseLLM`.  Swapping Anthropic
for OpenAI or Gemini is a one-line config change, and the offline
:class:`~rpa.llm.providers.MockLLM` used by the test-suite implements the same
contract.

Cross-cutting concerns handled here, once, for every provider:

* client-side rate limiting (token bucket, requests/minute);
* retries with exponential backoff + jitter on transient failures;
* usage accounting (calls, tokens, rough cost).
"""

from __future__ import annotations

import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..errors import LLMFatalError, LLMTransientError
from ..logging_utils import get_logger

#: USD per 1M tokens (input, output). Rough public list prices, used only to
#: print a cost estimate at the end of a run — never for billing decisions.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openai/gpt-oss-120b": (0.15, 0.75),
    "qwen/qwen3-32b": (0.29, 0.59),
    "mock-1": (0.0, 0.0),
}


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_seconds: float = 0.0
    attempts: int = 1


@dataclass
class Usage:
    """Thread-safe running total for one pipeline run."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, response: LLMResponse) -> None:
        with self._lock:
            self.calls += 1
            self.input_tokens += response.input_tokens
            self.output_tokens += response.output_tokens

    def cost_usd(self, model: str) -> float | None:
        prices = PRICE_TABLE.get(model)
        if prices is None:
            # Try a prefix match so dated model ids (…-20251001) still resolve.
            for key, value in PRICE_TABLE.items():
                if model.startswith(key):
                    prices = value
                    break
        if prices is None:
            return None
        in_price, out_price = prices
        return round(
            (self.input_tokens / 1_000_000) * in_price
            + (self.output_tokens / 1_000_000) * out_price,
            6,
        )


class RateLimiter:
    """Minimal token bucket: at most ``rpm`` calls per rolling minute."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, rpm)
        self._lock = threading.Lock()
        self._timestamps: list[float] = []

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                self._timestamps = [t for t in self._timestamps if now - t < 60.0]
                if len(self._timestamps) < self.rpm:
                    self._timestamps.append(now)
                    return
                sleep_for = 60.0 - (now - self._timestamps[0]) + 0.01
            get_logger().debug("Rate limit reached, sleeping", extra={"sleep": round(sleep_for, 2)})
            time.sleep(max(0.0, sleep_for))


class BaseLLM(ABC):
    """Common behaviour for all providers."""

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 2000,
        timeout: int = 120,
        max_retries: int = 4,
        requests_per_minute: int = 30,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.usage = Usage()
        self._limiter = RateLimiter(requests_per_minute)
        self._log = get_logger()

    # -- provider hook ----------------------------------------------------
    @abstractmethod
    def _call(
        self, system: str, user: str, *, json_mode: bool, max_tokens: int
    ) -> LLMResponse:
        """Perform one raw provider call. Raise ``LLMTransientError`` / ``LLMFatalError``."""

    # -- public API -------------------------------------------------------
    def complete(
        self,
        system: str,
        user: str,
        *,
        tag: str = "llm",
        json_mode: bool = True,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Call the model with rate limiting, retries and usage accounting.

        ``tag`` names the caller (e.g. ``analyzer``) and shows up in the log
        trace; the mock provider also uses it to pick a canned reply.
        """
        budget = max_tokens or self.max_output_tokens
        delay = 1.0
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            self._limiter.acquire()
            started = time.monotonic()
            try:
                response = self._call(system, user, json_mode=json_mode, max_tokens=budget)
            except LLMTransientError as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                sleep_for = delay + random.uniform(0, 0.5)
                self._log.warning(
                    "Transient LLM error, backing off",
                    extra={
                        "tag": tag,
                        "attempt": attempt,
                        "sleep": round(sleep_for, 2),
                        "error": str(exc)[:300],
                    },
                )
                time.sleep(sleep_for)
                delay = min(delay * 2, 30.0)
                continue
            except LLMFatalError:
                raise
            except Exception as exc:  # unknown SDK error → treat as fatal, but readable
                raise LLMFatalError(f"{type(exc).__name__}: {exc}") from exc

            response.latency_seconds = round(time.monotonic() - started, 3)
            response.attempts = attempt
            self.usage.add(response)
            self._log.debug(
                "LLM call complete",
                extra={
                    "tag": tag,
                    "model": self.model,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "latency": response.latency_seconds,
                    "api_attempts": attempt,
                },
            )
            return response

        raise LLMTransientError(
            f"{self.model} failed after {self.max_retries} attempts: {last_error}"
        )

    # -- helpers ----------------------------------------------------------
    @property
    def name(self) -> str:
        return f"{type(self).__name__}({self.model})"

    def cost_usd(self) -> float | None:
        return self.usage.cost_usd(self.model)
