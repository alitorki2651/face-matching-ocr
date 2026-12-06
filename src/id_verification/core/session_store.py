"""Encrypted ephemeral session store, challenge replay guard, and async job store."""

from __future__ import annotations

import threading
import time
from typing import Any

from redis import Redis

from id_verification.core.exceptions import ChallengeError, SessionNotFoundError
from id_verification.core.security import SecretCrypto


class EphemeralStore:
    """Stores encrypted session embeddings/results and single-use challenge nonces with TTL."""

    def __init__(
        self,
        crypto: SecretCrypto,
        session_ttl_seconds: int = 900,
        job_ttl_seconds: int = 1800,
        redis_client: Redis | None = None,
    ) -> None:
        self._crypto = crypto
        self._session_ttl = session_ttl_seconds
        self._job_ttl = job_ttl_seconds
        self._redis = redis_client
        self._lock = threading.Lock()
        self._mem: dict[str, tuple[float, str]] = {}

    def _set_encrypted(self, key: str, payload: dict[str, Any], ttl: int) -> None:
        ciphertext = self._crypto.encrypt_json(payload)
        if self._redis is not None:
            self._redis.setex(key, ttl, ciphertext)
        else:
            with self._lock:
                self._mem[key] = (time.monotonic() + ttl, ciphertext)

    def _get_encrypted(self, key: str) -> dict[str, Any] | None:
        if self._redis is not None:
            raw = self._redis.get(key)
            if raw is None:
                return None
            token = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            return self._crypto.decrypt_json(token)

        with self._lock:
            entry = self._mem.get(key)
            if entry is None:
                return None
            expires_at, token = entry
            if time.monotonic() > expires_at:
                del self._mem[key]
                return None
        return self._crypto.decrypt_json(token)

    def _delete(self, key: str) -> None:
        if self._redis is not None:
            self._redis.delete(key)
        else:
            with self._lock:
                self._mem.pop(key, None)

    def save_verification_session(self, session_id: str, payload: dict[str, Any]) -> None:
        self._set_encrypted(f"sess:{session_id}", payload, self._session_ttl)

    def get_verification_session(self, session_id: str) -> dict[str, Any]:
        data = self._get_encrypted(f"sess:{session_id}")
        if data is None:
            raise SessionNotFoundError()
        return data

    def delete_verification_session(self, session_id: str) -> None:
        self._delete(f"sess:{session_id}")

    def mark_challenge_used(self, nonce: str, ttl_seconds: int) -> None:
        """Atomically ensure a challenge nonce cannot be replayed."""
        key = f"chal:{nonce}"
        if self._redis is not None:
            was_set = self._redis.set(key, "1", ex=ttl_seconds, nx=True)
            if not was_set:
                raise ChallengeError("CHALLENGE_REPLAYED", "Challenge token has already been used.")
            return

        now = time.monotonic()
        with self._lock:
            existing = self._mem.get(key)
            if existing is not None and existing[0] > now:
                raise ChallengeError("CHALLENGE_REPLAYED", "Challenge token has already been used.")
            self._mem[key] = (now + ttl_seconds, "1")

    def save_job(self, job_id: str, payload: dict[str, Any]) -> None:
        self._set_encrypted(f"job:{job_id}", payload, self._job_ttl)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self._get_encrypted(f"job:{job_id}")

