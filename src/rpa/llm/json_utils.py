"""Turning model text into validated objects.

Even with JSON mode enabled, models occasionally wrap output in code fences,
prepend a sentence, or emit a trailing comma.  These helpers recover the JSON
object without resorting to a second (paid) round-trip whenever possible.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def extract_json_object(text: str) -> str | None:
    """Return the first balanced JSON object found in ``text``, or ``None``."""
    if not text:
        return None

    candidates: list[str] = []
    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text.strip())

    for candidate in candidates:
        block = _balanced_object(candidate)
        if block:
            return block
    return None


def _balanced_object(text: str) -> str | None:
    """Scan for a `{...}` block, respecting strings and escapes."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def loads_lenient(text: str) -> dict[str, Any]:
    """Parse JSON, applying small repairs before giving up.

    Raises ``ValueError`` when the text cannot be salvaged.
    """
    block = extract_json_object(text)
    if block is None:
        raise ValueError("No JSON object found in model output.")

    for attempt in (block, _TRAILING_COMMA_RE.sub(r"\1", block), _strip_control(block)):
        try:
            parsed = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("Model returned JSON that is not an object.")

    raise ValueError("Model output was not valid JSON after repair attempts.")


def _strip_control(text: str) -> str:
    """Escape raw control characters that appear *inside* JSON string literals.

    Models sometimes emit a literal newline in a long string value, which
    strict JSON rejects.  Whitespace outside strings is legal, so it is left
    untouched.
    """
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", text)
    out: list[str] = []
    in_string = False
    escaped = False
    for char in cleaned:
        if in_string:
            if escaped:
                escaped = False
                out.append(char)
                continue
            if char == "\\":
                escaped = True
                out.append(char)
                continue
            if char == '"':
                in_string = False
                out.append(char)
                continue
            if char == "\n":
                out.append("\\n")
            elif char == "\r":
                out.append("\\r")
            elif char == "\t":
                out.append("\\t")
            elif ord(char) < 32:
                continue  # drop other control bytes
            else:
                out.append(char)
            continue
        if char == '"':
            in_string = True
        out.append(char)
    return "".join(out)
