"""Domain error codes and exception classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from id_verification.core.messages import get_bilingual_error


@dataclass
class VerificationError(Exception):
    """Structured domain exception mapped to consistent API errors."""

    code: str
    message_en: str
    message_fa: str
    status_code: int = 400
    field: str | None = None
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        return f"[{self.code}] {self.message_en}"

    @classmethod
    def from_template(
        cls,
        template_key: str,
        *,
        status_code: int = 400,
        field: str | None = None,
        **kwargs: Any,
    ) -> VerificationError:
        """Build a VerificationError from a bilingual message catalog entry."""
        code, message_en, message_fa = get_bilingual_error(template_key, **kwargs)
        return cls(
            code=code,
            message_en=message_en,
            message_fa=message_fa,
            status_code=status_code,
            field=field,
        )


class InvalidFileError(VerificationError):
    """Raised when an uploaded file fails content, size, or container checks."""

    def __init__(
        self,
        code: str,
        message_en: str,
        message_fa: str,
        status_code: int = 400,
        field: str | None = None,
    ) -> None:
        super().__init__(
            code=code,
            message_en=message_en,
            message_fa=message_fa,
            status_code=status_code,
            field=field,
        )

    @classmethod
    def from_template(
        cls,
        template_key: str,
        *,
        status_code: int = 400,
        field: str | None = None,
        **kwargs: Any,
    ) -> InvalidFileError:
        """Build an InvalidFileError from a bilingual message catalog entry."""
        code, message_en, message_fa = get_bilingual_error(template_key, **kwargs)
        return cls(
            code=code,
            message_en=message_en,
            message_fa=message_fa,
            status_code=status_code,
            field=field,
        )


class AuthenticationError(VerificationError):
    """Raised on missing or invalid authentication credentials."""

    def __init__(
        self,
        message_en: str | None = None,
        message_fa: str | None = None,
    ) -> None:
        if message_en is None or message_fa is None:
            _, default_en, default_fa = get_bilingual_error("UNAUTHORIZED_DEFAULT")
            message_en = message_en or default_en
            message_fa = message_fa or default_fa
        super().__init__(
            code="UNAUTHORIZED",
            message_en=message_en,
            message_fa=message_fa,
            status_code=401,
        )

    @classmethod
    def from_template(cls, template_key: str, **kwargs: Any) -> AuthenticationError:
        """Build an AuthenticationError from a bilingual message catalog entry."""
        _, message_en, message_fa = get_bilingual_error(template_key, **kwargs)
        return cls(message_en=message_en, message_fa=message_fa)


class RateLimitExceededError(VerificationError):
    """Raised when a client exceeds configured request quotas."""

    def __init__(self, retry_after_seconds: int) -> None:
        code, message_en, message_fa = get_bilingual_error(
            "RATE_LIMIT_EXCEEDED",
            retry_after_seconds=retry_after_seconds,
        )
        super().__init__(
            code=code,
            message_en=message_en,
            message_fa=message_fa,
            status_code=429,
            details={"retry_after_seconds": retry_after_seconds},
        )


class ChallengeError(VerificationError):
    """Raised when an active liveness challenge token is invalid, expired, or reused."""

    def __init__(self, code: str, message_en: str, message_fa: str) -> None:
        super().__init__(
            code=code,
            message_en=message_en,
            message_fa=message_fa,
            status_code=400,
        )

    @classmethod
    def from_template(cls, template_key: str, **kwargs: Any) -> ChallengeError:
        """Build a ChallengeError from a bilingual message catalog entry."""
        code, message_en, message_fa = get_bilingual_error(template_key, **kwargs)
        return cls(code=code, message_en=message_en, message_fa=message_fa)

