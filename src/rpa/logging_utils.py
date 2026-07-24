"""Logging.

Two sinks:

* a human-readable console stream (Rich when available, plain otherwise);
* a machine-readable JSONL trace at ``<log_dir>/run-<run_id>.jsonl`` that
  records every node transition, LLM call and review verdict.

The JSONL trace is what you want when an agent misbehaves at 2am: it replays
the whole run, in order, with token counts and scores attached.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

LOGGER_NAME = "rpa"


class JsonlFormatter(logging.Formatter):
    """One JSON object per line; extra fields are merged in."""

    RESERVED = set(
        logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
    ) | {"message", "asctime", "taskName"}

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self.RESERVED and not key.startswith("_"):
                payload[key] = _safe(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    return str(value)


def setup_logging(
    level: str = "INFO",
    log_dir: str | None = "logs",
    run_id: str | None = None,
    console: bool = True,
) -> logging.Logger:
    """Configure and return the package logger. Safe to call more than once."""

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    if console:
        try:  # pragma: no cover - depends on optional dependency
            from rich.logging import RichHandler

            stream: logging.Handler = RichHandler(
                rich_tracebacks=True, show_path=False, markup=False
            )
            stream.setFormatter(logging.Formatter("%(message)s", datefmt="%H:%M:%S"))
        except Exception:  # pragma: no cover
            stream = logging.StreamHandler()
            stream.setFormatter(
                logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
            )
        logger.addHandler(stream)

    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
            name = f"run-{run_id}.jsonl" if run_id else "rpa.jsonl"
            file_handler = logging.FileHandler(os.path.join(log_dir, name), encoding="utf-8")
            file_handler.setFormatter(JsonlFormatter())
            file_handler.setLevel(logging.DEBUG)
            logger.addHandler(file_handler)
        except OSError as exc:  # read-only filesystem, e.g. some PaaS sandboxes
            logger.warning("File logging disabled: %s", exc)

    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)
