"""Shared pytest fixtures and synthetic image/video test generators."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from id_verification.config import Settings

ROOT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT_DIR


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    tmp_dir = tmp_path_factory.mktemp("runtime_tmp")
    return Settings(
        app_env="test",
        api_keys="test-api-key",
        jwt_secret_key="test-jwt-secret-key-at-least-32-bytes",
        encryption_key="test-encryption-secret-key-32-bytes",
        challenge_signing_key="test-challenge-secret-key-32-bytes",
        model_dir=ROOT_DIR / "models",
        temp_dir=tmp_dir,
        rate_limit_requests=100,
        rate_limit_window_seconds=60,
        redis_url="",
    )


def encode_jpeg(img_bgr: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def write_mp4_bytes(frames: list[np.ndarray], fps: float = 12.0, out_path: Path | None = None) -> bytes:
    """Encode BGR frames to an MP4 byte payload without external shell calls."""
    import tempfile

    assert frames
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    if out_path is None:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            target = Path(tf.name)
    else:
        target = out_path

    writer = cv2.VideoWriter(str(target), fourcc, fps, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    data = target.read_bytes()
    if out_path is None:
        target.unlink(missing_ok=True)
    return data

