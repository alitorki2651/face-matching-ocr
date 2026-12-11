"""Unit tests for temporal/passive liveness forensics, video pipeline, and decision rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.conftest import write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.storage import ValidatedVideoMetadata
from id_verification.pipelines.face.detector import DetectedFace
from id_verification.pipelines.face.verifier import CardPortraitEmbedding, FaceQualityMetrics
from id_verification.pipelines.liveness.pipeline import VideoVerificationPipeline
from id_verification.pipelines.liveness.temporal import analyze_temporal_forensics
from id_verification.schemas.common import (
    CardType,
    ExtractionStatus,
    FaceVerificationStatus,
    OverallVerificationStatus,
    VideoVerificationStatus,
)
from id_verification.schemas.face import VerifyFaceResponse
from id_verification.schemas.ocr import ExtractResponse
from id_verification.schemas.video import VerifyVideoResponse
from id_verification.services.verification_service import _compute_overall_decision


def _fake_face(cx: float = 120.0, cy: float = 120.0, scale_nose_x: float = 0.0) -> DetectedFace:
    pts = np.array(
        [
            [cx - 20, cy - 15],
            [cx + 20, cy - 15],
            [cx + scale_nose_x, cy + 5],
            [cx - 15, cy + 25],
            [cx + 15, cy + 25],
        ],
        dtype=np.float32,
    )
    return DetectedFace(x=int(cx - 45), y=int(cy - 55), width=90, height=110, score=0.95, landmarks_5pt=pts)


def test_static_photo_video_detected() -> None:
    rng = np.random.default_rng(42)
    static_frame = rng.integers(50, 200, size=(240, 240, 3), dtype=np.uint8)
    frames = [static_frame.copy() for _ in range(10)]
    faces = [_fake_face() for _ in range(10)]
    res = analyze_temporal_forensics(frames, faces, min_temporal_motion=0.0025)
    assert res.static_frame_detected is True
    assert res.temporal_motion_score == 0.0


def test_planar_2d_photo_pan_flagged() -> None:
    # Shifting rigid frame + rigid landmarks horizontally without 3D internal geometry shift
    base = np.zeros((240, 240, 3), dtype=np.uint8)
    cv_frames = []
    faces = []
    for i in range(10):
        f = base.copy()
        shift = i * 8
        f[40:200, 40 + shift : 160 + shift] = 180
        cv_frames.append(f)
        faces.append(_fake_face(cx=100 + shift, cy=120, scale_nose_x=0.0))

    res = analyze_temporal_forensics(cv_frames, faces, min_temporal_motion=0.0025)
    assert res.planar_2d_motion_suspected is True


def test_overall_decision_never_auto_approves_failures() -> None:
    good_ocr = ExtractResponse(
        request_id="r1",
        card_type=CardType.NEW_SMART,
        national_id_valid=True,
        portrait_detected=True,
        extraction_status=ExtractionStatus.SUCCESS,
    )
    good_face = VerifyFaceResponse(
        request_id="r1",
        verified=True,
        match_score=0.65,
        threshold=0.40,
        review_threshold=0.32,
        status=FaceVerificationStatus.VERIFIED,
    )
    good_video = VerifyVideoResponse(
        request_id="r1",
        verified=True,
        match_score=0.62,
        threshold=0.40,
        liveness_score=0.88,
        liveness_passed=True,
        status=VideoVerificationStatus.VERIFIED,
    )
    assert _compute_overall_decision(good_ocr, good_face, good_video) == (
        OverallVerificationStatus.VERIFIED,
        True,
        False,
    )

    # Invalid National ID checksum -> hard REJECTED
    bad_ocr = good_ocr.model_copy(update={"national_id_valid": False})
    assert _compute_overall_decision(bad_ocr, good_face, good_video) == (
        OverallVerificationStatus.REJECTED,
        False,
        False,
    )

    # Borderline face match -> MANUAL_REVIEW
    inconclusive_face = good_face.model_copy(
        update={"verified": False, "status": FaceVerificationStatus.INCONCLUSIVE}
    )
    assert _compute_overall_decision(good_ocr, inconclusive_face, good_video) == (
        OverallVerificationStatus.MANUAL_REVIEW,
        False,
        True,
    )

    # Liveness failed -> hard REJECTED
    spoof_video = good_video.model_copy(
        update={
            "verified": False,
            "liveness_passed": False,
            "status": VideoVerificationStatus.LIVENESS_FAILED,
        }
    )
    assert _compute_overall_decision(good_ocr, good_face, spoof_video) == (
        OverallVerificationStatus.REJECTED,
        False,
        False,
    )

    # Missing video cannot auto-approve when liveness is enabled
    assert _compute_overall_decision(good_ocr, good_face, None, liveness_enabled=True) == (
        OverallVerificationStatus.MANUAL_REVIEW,
        False,
        True,
    )

    # When liveness is disabled, omitted video or matched video without liveness passes
    assert _compute_overall_decision(good_ocr, good_face, None, liveness_enabled=False) == (
        OverallVerificationStatus.VERIFIED,
        True,
        False,
    )
    disabled_liveness_video = good_video.model_copy(
        update={"liveness_enabled": False, "liveness_passed": False, "liveness_score": 0.0}
    )
    assert _compute_overall_decision(
        good_ocr, good_face, disabled_liveness_video, liveness_enabled=False
    ) == (OverallVerificationStatus.VERIFIED, True, False)

    mismatched_video = disabled_liveness_video.model_copy(
        update={"verified": False, "status": VideoVerificationStatus.NOT_MATCHED}
    )
    assert _compute_overall_decision(
        good_ocr, good_face, mismatched_video, liveness_enabled=False
    ) == (OverallVerificationStatus.REJECTED, False, False)


def test_settings_liveness_enabled_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVENESS_ENABLED", "false")
    cfg = Settings(_env_file=None, app_env="test")
    assert cfg.liveness_enabled is False


def test_video_pipeline_skips_liveness_when_disabled(tmp_path: Path) -> None:
    class _StubDetector:
        def __init__(self, dets: list[DetectedFace]) -> None:
            self._dets = dets

        def detect(self, _img: np.ndarray, score_threshold: float | None = None) -> list[DetectedFace]:
            return list(self._dets)

    class _SeqEmbedder:
        def __init__(self, vectors: list[np.ndarray]) -> None:
            self._vectors = vectors
            self._idx = 0

        def embed_aligned(self, _aligned: np.ndarray) -> np.ndarray:
            vec = self._vectors[self._idx % len(self._vectors)]
            self._idx += 1
            return vec

    pts = np.array([[40, 40], [80, 40], [60, 65], [45, 90], [75, 90]], dtype=np.float32)
    det = DetectedFace(x=10, y=10, width=100, height=110, score=0.95, landmarks_5pt=pts)
    rng = np.random.default_rng(7)
    textured = rng.integers(50, 200, size=(160, 160, 3), dtype=np.uint8)

    emb_a = np.zeros(512, dtype=np.float32)
    emb_a[0] = 1.0
    portrait = CardPortraitEmbedding(
        embedding=emb_a,
        quality=FaceQualityMetrics(face_detected=True, face_count=1),
        upright_card_bgr=textured,
    )

    vid_path = tmp_path / "static.mp4"
    vid_bytes = write_mp4_bytes([textured.copy() for _ in range(12)], fps=12.0, out_path=vid_path)
    meta = ValidatedVideoMetadata(
        mime_type="video/mp4",
        size_bytes=len(vid_bytes),
        duration_seconds=2.0,
        fps=12.0,
        frame_count=12,
        width=160,
        height=160,
    )

    enabled_cfg = Settings(_env_file=None, app_env="test", liveness_enabled=True)
    with pytest.raises(ValueError, match="passive_antispoof"):
        VideoVerificationPipeline(
            settings=enabled_cfg,
            face_detector=_StubDetector([det]),
            face_embedder=_SeqEmbedder([emb_a]),
            passive_antispoof=None,
        )

    disabled_cfg = Settings(
        _env_file=None,
        app_env="test",
        liveness_enabled=False,
    )
    pipe = VideoVerificationPipeline(
        settings=disabled_cfg,
        face_detector=_StubDetector([det]),
        face_embedder=_SeqEmbedder([emb_a]),
        passive_antispoof=None,
    )

    # Static video matches face cleanly without LIVENESS_FAILED when liveness is disabled
    res = pipe.verify_video(vid_path, meta, portrait, "vid-disabled")
    assert res.verified is True
    assert res.status == VideoVerificationStatus.VERIFIED
    assert res.liveness_enabled is False
    assert res.liveness_passed is False
    assert res.liveness_score == 0.0
    assert not hasattr(res, "challenge_verified")
    assert res.spoof_signals.static_frame_detected is False
    assert res.spoof_signals.passive_spoof_detected is False
    assert res.errors == []

    # Inconsistent intra-video embeddings degrade to INCONCLUSIVE instead of LIVENESS_FAILED
    inconsistent_pipe = VideoVerificationPipeline(
        settings=disabled_cfg,
        face_detector=_StubDetector([det]),
        face_embedder=_SeqEmbedder([emb_a, -emb_a]),
        passive_antispoof=None,
    )
    res_inc = inconsistent_pipe.verify_video(vid_path, meta, portrait, "vid-disabled-inc")
    assert res_inc.verified is False
    assert res_inc.status == VideoVerificationStatus.INCONCLUSIVE
    assert res_inc.liveness_enabled is False
    assert res_inc.errors[0].code == "FACE_TRACKING_INCONSISTENT"


def test_video_pipeline_verifies_passive_and_temporal_liveness_without_challenge(
    tmp_path: Path,
) -> None:
    class _SeqDetector:
        def __init__(self, dets_seq: list[list[DetectedFace]]) -> None:
            self._dets_seq = dets_seq
            self._idx = 0

        def detect(self, _img: np.ndarray, score_threshold: float | None = None) -> list[DetectedFace]:
            dets = self._dets_seq[self._idx % len(self._dets_seq)]
            self._idx += 1
            return list(dets)

    class _ConstEmbedder:
        def __init__(self, vec: np.ndarray) -> None:
            self._vec = vec

        def embed_aligned(self, _aligned: np.ndarray) -> np.ndarray:
            return self._vec

    class _StubPassive:
        def __init__(self, score: float) -> None:
            self._score = score

        def predict_frame_liveness(self, _frame: np.ndarray, _face: DetectedFace) -> float:
            return self._score

    emb = np.zeros(512, dtype=np.float32)
    emb[0] = 1.0
    dets_seq = [[_fake_face(cx=80.0, cy=80.0, scale_nose_x=float((i % 5) - 2) * 3.0)] for i in range(12)]

    # Build dynamic non-periodic face-like frames with smooth shading & natural edges
    import cv2

    base = np.full((160, 160, 3), 115, dtype=np.uint8)
    cv2.ellipse(base, (80, 80), (42, 54), 0, 0, 360, (165, 145, 130), -1)
    cv2.circle(base, (62, 65), 6, (50, 45, 45), -1)
    cv2.circle(base, (98, 65), 6, (50, 45, 45), -1)
    cv2.ellipse(base, (80, 102), (16, 6), 0, 0, 180, (70, 55, 55), 3)
    base = cv2.GaussianBlur(base, (5, 5), 1.2)

    dynamic_frames = []
    for i in range(12):
        frame = base.copy()
        dx = (i % 5) - 2
        dy = (i % 3) - 1
        cv2.circle(frame, (80 + dx * 2, 82 + dy * 2), 8, (185, 160, 145), -1)
        cv2.ellipse(frame, (80 + dx, 102 + dy), (16, 6 + (i % 3)), 0, 0, 180, (65, 50, 50), 3)
        frame = np.clip(frame.astype(np.int32) + (i - 6) * 3, 40, 220).astype(np.uint8)
        dynamic_frames.append(frame)

    portrait = CardPortraitEmbedding(
        embedding=emb,
        quality=FaceQualityMetrics(face_detected=True, face_count=1),
        upright_card_bgr=base,
    )
    vid_path = tmp_path / "dynamic.mp4"
    vid_bytes = write_mp4_bytes(dynamic_frames, fps=12.0, out_path=vid_path)
    meta = ValidatedVideoMetadata(
        mime_type="video/mp4",
        size_bytes=len(vid_bytes),
        duration_seconds=1.0,
        fps=12.0,
        frame_count=12,
        width=160,
        height=160,
    )

    cfg = Settings(_env_file=None, app_env="test", liveness_enabled=True)
    live_pipe = VideoVerificationPipeline(
        settings=cfg,
        face_detector=_SeqDetector(dets_seq),
        face_embedder=_ConstEmbedder(emb),
        passive_antispoof=_StubPassive(0.92),
    )
    res_ok = live_pipe.verify_video(vid_path, meta, portrait, "vid-live-no-chal")
    assert res_ok.verified is True
    assert res_ok.status == VideoVerificationStatus.VERIFIED
    assert res_ok.liveness_enabled is True
    assert res_ok.liveness_passed is True
    assert res_ok.liveness_score == pytest.approx(0.92, abs=1e-4)
    assert "challenge_verified" not in res_ok.model_dump()

    spoof_pipe = VideoVerificationPipeline(
        settings=cfg,
        face_detector=_SeqDetector(dets_seq),
        face_embedder=_ConstEmbedder(emb),
        passive_antispoof=_StubPassive(0.20),
    )
    res_spoof = spoof_pipe.verify_video(vid_path, meta, portrait, "vid-spoof-passive")
    assert res_spoof.verified is False
    assert res_spoof.liveness_passed is False
    assert res_spoof.status == VideoVerificationStatus.LIVENESS_FAILED
    assert any(err.code == "PASSIVE_LIVENESS_FAILED" for err in res_spoof.errors)

