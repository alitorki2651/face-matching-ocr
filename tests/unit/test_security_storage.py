"""Unit tests for authentication, rate limiting, PII log redaction, and temp storage."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import numpy as np
import pytest
from tests.conftest import encode_jpeg, write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.exceptions import (
    AuthenticationError,
    InvalidFileError,
    RateLimitExceededError,
)
from id_verification.core.logging import redact_sensitive_processor
from id_verification.core.rate_limit import RateLimiter
from id_verification.core.security import verify_api_credentials
from id_verification.core.storage import TempStorageManager, decode_and_validate_image


def test_api_credentials_api_key_and_jwt(test_settings: Settings) -> None:
    client = verify_api_credentials("test-api-key", None, test_settings)
    assert client.startswith("apikey:")

    with pytest.raises(AuthenticationError) as bad_key_exc:
        verify_api_credentials("wrong-key", None, test_settings)
    assert bad_key_exc.value.message_en.strip()
    assert bad_key_exc.value.message_fa.strip()

    bearer = jwt.encode(
        {"sub": "mobile-backend", "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        test_settings.jwt_secret_key,
        algorithm="HS256",
    )
    jwt_client = verify_api_credentials(None, f"Bearer {bearer}", test_settings)
    assert jwt_client.startswith("jwt:")

    with pytest.raises(AuthenticationError) as missing_exc:
        verify_api_credentials(None, None, test_settings)
    assert missing_exc.value.message_en.strip()
    assert missing_exc.value.message_fa.strip()


def test_rate_limiter_enforces_limit() -> None:
    rl = RateLimiter(max_requests=3, window_seconds=60)
    rl.check("client-1")
    rl.check("client-1")
    rl.check("client-1")
    with pytest.raises(RateLimitExceededError) as rl_exc:
        rl.check("client-1")
    assert rl_exc.value.message_en.strip()
    assert rl_exc.value.message_fa.strip()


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
    assert exc_info.value.message_en.strip()
    assert exc_info.value.message_fa.strip()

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
    assert v_exc.value.message_en.strip()
    assert v_exc.value.message_fa.strip()


def test_streaming_webm_without_duration_metadata_succeeds(test_settings: Settings) -> None:
    import shutil
    import subprocess

    from id_verification.pipelines.liveness.pipeline import sample_video_frames

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")

    def _make_streaming_webm(duration_s: float) -> bytes:
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=size=320x240:rate=15:duration={duration_s}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:duration={duration_s}",
                "-c:v",
                "libvpx",
                "-c:a",
                "libopus",
                "-f",
                "webm",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return res.stdout

    storage = TempStorageManager(Path(test_settings.temp_dir), ttl_seconds=60)
    webm_bytes = _make_streaming_webm(2.5)
    with storage.managed_video_file(webm_bytes, test_settings) as (path, meta):
        assert meta.mime_type == "video/webm"
        assert meta.frame_count > 30
        assert 2.0 <= meta.duration_seconds <= 3.0
        frames = sample_video_frames(path, target_frames=12, known_frame_count=meta.frame_count)
        assert len(frames) == 12

    long_cfg = test_settings.model_copy(update={"max_video_duration_seconds": 2.0})
    with pytest.raises(InvalidFileError) as long_exc, storage.managed_video_file(webm_bytes, long_cfg):
        pass
    assert long_exc.value.code == "VIDEO_TOO_LONG"
