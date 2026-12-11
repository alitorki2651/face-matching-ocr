"""Security primitives: API key and Bearer JWT authentication helpers."""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timedelta, timezone

import jwt

from id_verification.config import Settings
from id_verification.core.exceptions import AuthenticationError


def verify_api_credentials(
    api_key: str | None,
    authorization: str | None,
    settings: Settings,
) -> str:
    """Authenticate caller via X-API-Key or Bearer JWT; return anonymized client ID."""
    if api_key:
        for allowed in settings.parsed_api_keys:
            if hmac.compare_digest(api_key, allowed):
                digest = hashlib.sha256(allowed.encode("utf-8")).hexdigest()[:12]
                return f"apikey:{digest}"
        raise AuthenticationError.from_template("UNAUTHORIZED_INVALID_API_KEY")

    if authorization and authorization.lower().startswith("bearer "):
        jwt_secret = settings.effective_jwt_secret_key
        if not jwt_secret:
            raise AuthenticationError.from_template("UNAUTHORIZED_BEARER_NOT_CONFIGURED")
        token = authorization.split(" ", 1)[1].strip()
        try:
            claims = jwt.decode(
                token,
                jwt_secret,
                algorithms=[settings.jwt_algorithm],
            )
            subject = str(claims.get("sub") or "jwt-client")
            digest = hashlib.sha256(subject.encode("utf-8")).hexdigest()[:12]
            return f"jwt:{digest}"
        except jwt.PyJWTError as exc:
            raise AuthenticationError.from_template("UNAUTHORIZED_INVALID_BEARER") from exc

    raise AuthenticationError.from_template("UNAUTHORIZED_MISSING_CREDENTIALS")


def create_debug_bearer_token(
    settings: Settings,
    subject: str = "swagger-debug",
    ttl_seconds: int = 86400,
) -> str:
    """Issue a short-lived HS256 JWT for interactive Swagger UI testing in debug mode."""
    if not settings.is_debug_mode:
        raise RuntimeError("Debug bearer tokens can only be created when debug mode is enabled.")
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl_seconds)).timestamp()),
    }
    return jwt.encode(payload, settings.effective_jwt_secret_key, algorithm=settings.jwt_algorithm)
