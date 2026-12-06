"""Unit tests for temporal liveness forensics, active challenge trajectories, and decision rules."""

from __future__ import annotations

import numpy as np

from id_verification.pipelines.face.detector import DetectedFace
from id_verification.pipelines.liveness.active import verify_action_trajectories
from id_verification.pipelines.liveness.temporal import analyze_temporal_forensics
from id_verification.schemas.common import (
    CardType,
    ChallengeAction,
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


def test_active_challenge_trajectories() -> None:
    # Genuine blink curve + head turn left
    ears = [0.30, 0.29, 0.28, 0.14, 0.15, 0.29, 0.30]
    yaws = [0.0, 1.0, 2.0, 14.0, 18.0, 12.0, 2.0]
    pitches = [0.0, 0.5, -0.5, 0.2, 0.1, 0.0, 0.0]
    ok, failures = verify_action_trajectories(
        [ChallengeAction.BLINK, ChallengeAction.TURN_LEFT], ears, yaws, pitches
    )
    assert ok is True
    assert failures == []

    # Permanently closed eyes (static photo of closed eyes) must NOT pass blink
    static_closed_ears = [0.15] * 7
    ok_bad, failures_bad = verify_action_trajectories(
        [ChallengeAction.BLINK], static_closed_ears, yaws, pitches
    )
    assert ok_bad is False
    assert "CHALLENGE_BLINK_NOT_DETECTED" in failures_bad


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

