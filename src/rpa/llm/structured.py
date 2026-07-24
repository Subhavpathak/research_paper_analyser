"""Structured generation.

``generate_structured`` is the only way agents talk to a model.  It

1. asks the provider for JSON (native JSON mode where available),
2. extracts and leniently parses the object,
3. validates it against a Pydantic model,
4. and, if validation fails, sends the *validation error itself* back to the
   model once as a repair instruction before giving up.

That single repair pass removes almost all schema drift in practice, and it is
cheap: the repair prompt carries the error, not the paper.
"""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from ..errors import StructuredOutputError
from ..logging_utils import get_logger
from .base import BaseLLM
from .json_utils import loads_lenient

T = TypeVar("T", bound=BaseModel)

_REPAIR_SYSTEM = (
    "You fix malformed JSON. Return ONLY a corrected JSON object that satisfies "
    "the schema. Do not add commentary, explanations or code fences."
)


def generate_structured(
    llm: BaseLLM,
    *,
    system: str,
    user: str,
    model: type[T],
    tag: str,
    schema_text: str,
    max_tokens: int | None = None,
    repair_attempts: int = 1,
) -> T:
    """Call ``llm`` and return a validated instance of ``model``."""
    log = get_logger()
    response = llm.complete(system, user, tag=tag, json_mode=True, max_tokens=max_tokens)
    raw = response.text
    last_error = ""

    for attempt in range(repair_attempts + 1):
        try:
            payload = loads_lenient(raw)
            return model.model_validate(payload)
        except (ValueError, ValidationError) as exc:
            last_error = _describe(exc)
            if attempt == repair_attempts:
                break
            log.warning(
                "Structured output invalid, requesting repair",
                extra={"tag": tag, "error": last_error[:400]},
            )
            repair_user = (
                "The JSON below is invalid or does not match the required schema.\n\n"
                f"Schema:\n{schema_text}\n\n"
                f"Validation error:\n{last_error}\n\n"
                f"Invalid output:\n{raw[:6000]}\n\n"
                "Return the corrected JSON object only."
            )
            raw = llm.complete(
                _REPAIR_SYSTEM, repair_user, tag=f"{tag}:repair", json_mode=True
            ).text

    raise StructuredOutputError(
        f"[{tag}] could not produce valid {model.__name__}: {last_error}"
    )


def _describe(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = [
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()[:8]
        ]
        return "; ".join(parts)
    return str(exc)
