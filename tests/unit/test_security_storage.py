"""Unit tests for encryption, authentication, rate limiting, PII log redaction, and temp storage."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from tests.conftest import encode_jpeg, write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.exceptions import (
    AuthenticationError,
    ChallengeError,
    InvalidFileError,
    RateLimitExceededError,
)
from id_verification.core.logging import redact_sensitive_processor
from id_verification.core.rate_limit import RateLimiter
from id_verification.core.security import (
    ChallengeTokenManager,
    SecretCrypto,
    verify_api_credentials,
)
from id_verification.core.session_store import EphemeralStore
from id_verification.core.storage import TempStorageManager, decode_and_validate_image


def test_secret_crypto_roundtrip_and_tamper() -> None:
    crypto = SecretCrypto("my-secret-key")
    token = crypto.encrypt_json({"embedding": [0.1, 0.2], "card_type": "new_smart"})
    decoded = crypto.decrypt_json(token)
    assert decoded["card_type"] == "new_smart"

    tampered = token[:-2] + ("AA" if token[-2:] != "AA" else "BB")
    with pytest.raises((InvalidTag, ValueError)):
        crypto.decrypt_json(tampered)

    with pytest.raises(RuntimeError):
        SecretCrypto("", app_env="production")


def test_api_credentials_api_key_and_jwt(test_settings: Settings) -> None:
    client = verify_api_credentials("test-api-key", None, test_settings)
    assert client.startswith("apikey:")

    with pytest.raises(AuthenticationError):
        verify_api_credentials("wrong-key", None, test_settings)

    bearer = jwt.encode(
        {"sub": "mobile-backend", "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        test_settings.jwt_secret_key,
        algorithm="HS256",
    )
    jwt_client = verify_api_credentials(None, f"Bearer {bearer}", test_settings)
    assert jwt_client.startswith("jwt:")

    with pytest.raises(AuthenticationError):
        verify_api_credentials(None, None, test_settings)


def test_challenge_token_unpredictable_and_single_use(test_settings: Settings) -> None:
    crypto = SecretCrypto(test_settings.encryption_key)
    store = EphemeralStore(crypto=crypto)
    mgr = ChallengeTokenManager(test_settings.challenge_signing_key, ttl_seconds=60)

    issued = mgr.issue(num_actions=2)
    assert len(issued.challenges) == 2
    assert len(issued.challenges_fa) == 2
    assert len(issued.instructions) == 2
    assert len(issued.instructions_fa) == 2
    assert all(isinstance(fa, str) and fa.strip() for fa in issued.challenges_fa)
    assert all(isinstance(fa, str) and fa.strip() for fa in issued.instructions_fa)

    nonce, parsed_actions = mgr.verify(issued.challenge_token)
    assert parsed_actions == issued.challenges

    store.mark_challenge_used(nonce, ttl_seconds=60)
    with pytest.raises(ChallengeError):
        store.mark_challenge_used(nonce, ttl_seconds=60)


def test_rate_limiter_enforces_limit() -> None:
    rl = RateLimiter(max_requests=3, window_seconds=60)
    rl.check("client-1")
    rl.check("client-1")
    rl.check("client-1")
    with pytest.raises(RateLimitExceededError):
        rl.check("client-1")


def test_logging_redacts_pii_and_biometrics() -> None:
    event = {
        "event": "test_event",
        "national_id": "0499370899",
        "first_name": "علی",
        "face_embedding": [0.01] * 512,
        "msg": "processed 0499370899",
    }
    redacted = redact_sensitive_processor(logging.getLogger("test"), "info", event)
    assert redacted["national_id"] == "[REDACTED]"
    assert redacted["first_name"] == "[REDACTED]"
    assert redacted["face_embedding"] == "[REDACTED]"
    assert "0499370899" not in redacted["msg"]


def test_magic_byte_validation_and_temp_video_deletion(test_settings: Settings) -> None:
    # Disguised executable/script renamed to .jpg must be rejected
    with pytest.raises(InvalidFileError) as exc_info:
        decode_and_validate_image(b"#!/bin/sh\necho pwned\n", test_settings, "national_card_image")
    assert exc_info.value.code == "UNSUPPORTED_IMAGE_FORMAT"

    # Valid JPEG passes
    valid_img = np.full((128, 128, 3), 180, dtype=np.uint8)
    decoded = decode_and_validate_image(encode_jpeg(valid_img), test_settings, "face_image")
    assert decoded.shape == (128, 128, 3)

    # Temp video file is created during processing and deleted immediately afterwards
    storage = TempStorageManager(Path(test_settings.temp_dir), ttl_seconds=60)
    frames = [np.full((240, 240, 3), i * 8 % 255, dtype=np.uint8) for i in range(24)]
    video_bytes = write_mp4_bytes(frames, fps=12.0)

    captured_path: Path | None = None
    with storage.managed_video_file(video_bytes, test_settings) as (path, meta):
        captured_path = path
        assert path.exists()
        assert meta.duration_seconds >= 1.5
    assert captured_path is not None
    assert not captured_path.exists()

    # Too short video must be rejected
    short_bytes = write_mp4_bytes(frames[:4], fps=12.0)
    with pytest.raises(InvalidFileError) as v_exc, storage.managed_video_file(short_bytes, test_settings):
        pass
    assert v_exc.value.code == "VIDEO_TOO_SHORT"
