"""Exception hierarchy.

Keeping these distinct lets the Boss Agent decide *how* to fail: a transient
provider error is worth retrying, a malformed PDF is not.
"""

from __future__ import annotations


class RPAError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(RPAError):
    """Missing API key, unknown provider, impossible threshold."""


class PaperLoadError(RPAError):
    """The source could not be downloaded, opened or decoded."""


class EmptyPaperError(PaperLoadError):
    """The file opened but contained no extractable text (likely a scanned PDF)."""


class LLMError(RPAError):
    """Base class for provider failures."""


class LLMTransientError(LLMError):
    """Rate limit, timeout, 5xx — worth retrying with backoff."""


class LLMFatalError(LLMError):
    """Bad key, unknown model, malformed request — retrying will not help."""


class StructuredOutputError(RPAError):
    """The model's reply could not be parsed into the expected schema."""


class AgentFailure(RPAError):
    """A sub-agent could not produce a usable draft after all retries."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"[{stage}] {message}")
