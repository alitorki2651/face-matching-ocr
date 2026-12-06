"""Domain error codes and exception classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class VerificationError(Exception):
    """Structured domain exception mapped to consistent API errors."""

    code: str
    message: str
    status_code: int = 400
    field: str | None = None
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class InvalidFileError(VerificationError):
    """Raised when an uploaded file fails content, size, or container checks."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(code=code, message=message, status_code=status_code)


class AuthenticationError(VerificationError):
    """Raised on missing or invalid authentication credentials."""

    def __init__(self, message: str = "Authentication credentials required or invalid.") -> None:
        super().__init__(code="UNAUTHORIZED", message=message, status_code=401)


class RateLimitExceededError(VerificationError):
    """Raised when a client exceeds configured request quotas."""

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(
            code="RATE_LIMIT_EXCEEDED",
            message=f"Rate limit exceeded. Retry after {retry_after_seconds} seconds.",
            status_code=429,
            details={"retry_after_seconds": retry_after_seconds},
        )


class SessionNotFoundError(VerificationError):
    """Raised when a verification session token is missing, invalid, or expired."""

    def __init__(self, message: str = "Verification session not found or expired.") -> None:
        super().__init__(code="SESSION_NOT_FOUND", message=message, status_code=404)


class ChallengeError(VerificationError):
    """Raised when an active liveness challenge token is invalid, expired, or reused."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code=code, message=message, status_code=400)

