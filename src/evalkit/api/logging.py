"""Structured JSON logging without secrets, prompts, or API keys."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

_SAFE_EXTRA_FIELDS = (
    "request_id",
    "method",
    "path",
    "status_code",
    "duration_ms",
    "run_id",
    "key_id",
)


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _SAFE_EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = str(value) if field in {"run_id", "key_id"} else value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, separators=(",", ":"))


def configure_json_logging(level: int = logging.INFO) -> None:
    """Configure the ``evalkit.api`` logger to emit structured JSON lines."""
    logger = logging.getLogger("evalkit.api")
    logger.setLevel(level)
    if not any(isinstance(handler.formatter, JsonLogFormatter) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.propagate = False
