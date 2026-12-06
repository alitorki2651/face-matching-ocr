"""Unit tests for face quality gating and multi-face/blur/lighting rejection."""

from __future__ import annotations

import numpy as np

from id_verification.pipelines.face.detector import DetectedFace
from id_verification.pipelines.face.quality import assess_face_quality


def _det(x: int = 80, y: int = 80, w: int = 120, h: int = 140, score: float = 0.95) -> DetectedFace:
    pts = np.array(
        [[x + 35, y + 45], [x + 85, y + 45], [x + 60, y + 75], [x + 40, y + 105], [x + 80, y + 105]],
        dtype=np.float32,
    )
    return DetectedFace(x=x, y=y, width=w, height=h, score=score, landmarks_5pt=pts)


def test_quality_rejects_no_face_and_multi_face() -> None:
    img = np.full((300, 300, 3), 140, dtype=np.uint8)
    no_face = assess_face_quality(img, [], min_size_px=64, min_laplacian_var=30.0)
    assert no_face.passed is False
    assert no_face.failure_code == "FACE_NOT_DETECTED"
    assert no_face.failure_message_en and no_face.failure_message_fa

    multi = assess_face_quality(img, [_det(), _det(x=160)], min_size_px=64, min_laplacian_var=30.0)
    assert multi.passed is False
    assert multi.failure_code == "MULTIPLE_FACES_DETECTED"
    assert multi.failure_message_en and multi.failure_message_fa


def test_quality_rejects_blurry_dark_and_small_faces() -> None:
    # Uniform flat gray -> Laplacian variance 0 -> blurry
    flat = np.full((300, 300, 3), 140, dtype=np.uint8)
    blurry = assess_face_quality(flat, [_det()], min_size_px=64, min_laplacian_var=30.0)
    assert blurry.passed is False
    assert blurry.failure_code == "LOW_QUALITY_BLURRY"
    assert blurry.failure_message_en and blurry.failure_message_fa

    # Sharp textured face region that is too dark
    rng = np.random.default_rng(7)
    dark = rng.integers(0, 18, size=(300, 300, 3), dtype=np.uint8)
    too_dark = assess_face_quality(dark, [_det()], min_size_px=64, min_laplacian_var=5.0)
    assert too_dark.passed is False
    assert too_dark.failure_code == "LOW_QUALITY_LIGHTING"
    assert too_dark.failure_message_en and too_dark.failure_message_fa

    # Small face
    small = assess_face_quality(flat, [_det(w=32, h=36)], min_size_px=64, min_laplacian_var=10.0)
    assert small.passed is False
    assert small.failure_code == "LOW_QUALITY_FACE_TOO_SMALL"
    assert small.failure_message_en and small.failure_message_fa

