"""Privacy-safe structured logging that redacts PII and biometric data."""

from __future__ import annotations

import logging
import re
from typing import Any

import structlog

_SENSITIVE_KEYS = {
    "national_id",
    "first_name",
    "last_name",
    "father_name",
    "birth_date",
    "original_values",
    "embedding",
    "face_embedding",
    "portrait_embedding",
    "normed_embedding",
    "api_key",
    "authorization",
    "token",
    "session_payload",
    "raw_text",
}

_DIGITS_10_RE = re.compile(r"\b\d{10}\b")


def _redact_value(key: str, value: Any) -> Any:
    lowered = key.lower()
    if any(sensitive in lowered for sensitive in _SENSITIVE_KEYS):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {k: _redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, list):
        if len(value) > 16 and all(isinstance(x, (int, float)) for x in value[:5]):
            return f"[VECTOR len={len(value)} REDACTED]"
        return [_redact_value(key, item) for item in value]
    if isinstance(value, str):
        return _DIGITS_10_RE.sub("[ID_REDACTED]", value)
    return value


def redact_sensitive_processor(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Strip sensitive citizen PII, credentials, and embeddings before emitting logs."""
    return {k: _redact_value(str(k), v) for k, v in event_dict.items()}


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog JSON logging with privacy redaction."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(message)s")

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            redact_sensitive_processor,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound privacy-safe logger."""
    return structlog.get_logger(name)

