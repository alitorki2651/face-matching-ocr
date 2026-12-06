"""Security primitives: authentication, AES-GCM encryption, and challenge tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from id_verification.config import Settings
from id_verification.core.exceptions import AuthenticationError, ChallengeError
from id_verification.schemas.common import ChallengeAction

_CHALLENGE_INSTRUCTIONS: dict[ChallengeAction, str] = {
    ChallengeAction.BLINK: "Blink both eyes naturally once.",
    ChallengeAction.TURN_LEFT: "Slowly turn your head to the left.",
    ChallengeAction.TURN_RIGHT: "Slowly turn your head to the right.",
    ChallengeAction.LOOK_UP: "Slightly tilt your head upward.",
    ChallengeAction.LOOK_DOWN: "Slightly tilt your head downward.",
}

_CHALLENGE_LABELS_FA: dict[ChallengeAction, str] = {
    ChallengeAction.BLINK: "پلک زدن",
    ChallengeAction.TURN_LEFT: "چرخش سر به چپ",
    ChallengeAction.TURN_RIGHT: "چرخش سر به راست",
    ChallengeAction.LOOK_UP: "نگاه به بالا",
    ChallengeAction.LOOK_DOWN: "نگاه به پایین",
}

_CHALLENGE_INSTRUCTIONS_FA: dict[ChallengeAction, str] = {
    ChallengeAction.BLINK: "یک بار به‌طور طبیعی پلک بزنید.",
    ChallengeAction.TURN_LEFT: "سر خود را به آرامی به سمت چپ بچرخانید.",
    ChallengeAction.TURN_RIGHT: "سر خود را به آرامی به سمت راست بچرخانید.",
    ChallengeAction.LOOK_UP: "سر خود را کمی به سمت بالا بگیرید.",
    ChallengeAction.LOOK_DOWN: "سر خود را کمی به سمت پایین بگیرید.",
}


@dataclass(frozen=True)
class IssuedChallenge:
    """Issued active liveness challenge payload with English and Persian values."""

    challenge_token: str
    challenges: list[ChallengeAction]
    challenges_fa: list[str]
    expires_at: datetime
    instructions: list[str]
    instructions_fa: list[str]
    nonce: str


class SecretCrypto:
    """AES-256-GCM symmetric encryption for ephemeral sessions and async jobs."""

    def __init__(self, encoded_key: str, app_env: str = "development") -> None:
        if encoded_key:
            raw = self._decode_key(encoded_key)
        else:
            if app_env == "production":
                raise RuntimeError("ENCRYPTION_KEY must be configured in production.")
            raw = AESGCM.generate_key(bit_length=256)
        self._aes = AESGCM(raw)

    @staticmethod
    def _decode_key(encoded_key: str) -> bytes:
        padded = encoded_key.strip()
        try:
            raw = base64.urlsafe_b64decode(padded + "=" * (-len(padded) % 4))
            if len(raw) == 32:
                return raw
        except Exception:
            pass
        # Fall back to deterministic 32-byte key derivation from configured secret string.
        return hashlib.sha256(padded.encode("utf-8")).digest()

    def encrypt_json(self, payload: dict[str, Any]) -> str:
        nonce = os.urandom(12)
        plaintext = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ciphertext = self._aes.encrypt(nonce, plaintext, None)
        return base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")

    def decrypt_json(self, token: str) -> dict[str, Any]:
        blob = base64.urlsafe_b64decode(token.encode("ascii"))
        if len(blob) < 13:
            raise ValueError("Encrypted payload too short.")
        nonce, ciphertext = blob[:12], blob[12:]
        plaintext = self._aes.decrypt(nonce, ciphertext, None)
        return json.loads(plaintext.decode("utf-8"))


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
        raise AuthenticationError("Invalid API key.")

    if authorization and authorization.lower().startswith("bearer "):
        jwt_secret = settings.effective_jwt_secret_key
        if not jwt_secret:
            raise AuthenticationError("Bearer token authentication is not configured.")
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
            raise AuthenticationError("Invalid or expired bearer token.") from exc

    raise AuthenticationError("Missing API key or bearer token.")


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


class ChallengeTokenManager:
    """Issues and verifies unpredictable single-use active liveness challenge tokens."""

    def __init__(self, signing_key: str, ttl_seconds: int = 120) -> None:
        self._signing_key = signing_key
        self._ttl_seconds = ttl_seconds
        self._rng = secrets.SystemRandom()

    def issue(self, num_actions: int = 2) -> IssuedChallenge:
        pool = list(ChallengeAction)
        count = max(1, min(num_actions, len(pool)))
        actions = self._rng.sample(pool, k=count)
        # Ensure at least one non-blink geometric/pose movement when count >= 2
        if count >= 2 and all(a == ChallengeAction.BLINK for a in actions):
            actions[-1] = ChallengeAction.TURN_LEFT

        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=self._ttl_seconds)
        nonce = secrets.token_urlsafe(16)
        payload = {
            "jti": nonce,
            "challenges": [a.value for a in actions],
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
        }
        token = jwt.encode(payload, self._signing_key, algorithm="HS256")
        return IssuedChallenge(
            challenge_token=token,
            challenges=actions,
            challenges_fa=[_CHALLENGE_LABELS_FA[a] for a in actions],
            expires_at=expires_at,
            instructions=[_CHALLENGE_INSTRUCTIONS[a] for a in actions],
            instructions_fa=[_CHALLENGE_INSTRUCTIONS_FA[a] for a in actions],
            nonce=nonce,
        )

    def verify(self, token: str) -> tuple[str, list[ChallengeAction]]:
        try:
            claims = jwt.decode(token, self._signing_key, algorithms=["HS256"])
        except jwt.ExpiredSignatureError as exc:
            raise ChallengeError("CHALLENGE_EXPIRED", "Liveness challenge token has expired.") from exc
        except jwt.PyJWTError as exc:
            raise ChallengeError("CHALLENGE_INVALID", "Invalid liveness challenge token.") from exc

        nonce = str(claims.get("jti", ""))
        raw_actions = claims.get("challenges", [])
        if not nonce or not isinstance(raw_actions, list) or not raw_actions:
            raise ChallengeError("CHALLENGE_INVALID", "Malformed liveness challenge token.")
        try:
            actions = [ChallengeAction(item) for item in raw_actions]
        except ValueError as exc:
            raise ChallengeError("CHALLENGE_INVALID", "Unsupported action in challenge token.") from exc
        return nonce, actions

