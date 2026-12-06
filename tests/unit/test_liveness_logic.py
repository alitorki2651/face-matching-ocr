"""Unit tests for temporal liveness forensics, active challenge trajectories, and decision rules."""

from __future__ import annotations

import numpy as np

from id_verification.pipelines.face.detector import DetectedFace
from id_verification.pipelines.liveness.active import (
    _LEFT_EYE_IDX,
    _POSE_LANDMARK_IDS,
    _RIGHT_EYE_IDX,
    compute_ear,
    estimate_head_pose_angles,
    verify_action_trajectories,
)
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

    # Insufficient pitch frames must fail cleanly rather than raising on empty median
    ok_short, failures_short = verify_action_trajectories(
        [ChallengeAction.LOOK_DOWN], ears, yaws, [0.0, 0.1]
    )
    assert ok_short is False
    assert failures_short == ["INSUFFICIENT_LANDMARK_FRAMES"]


def _project_pose_landmarks(rx_deg: float, ry_deg: float, width: int = 720, height: int = 1280) -> np.ndarray:
    """Project a symmetric 3D face in OpenCV camera coordinates (+X right, +Y down, +Z away) to 478x2 landmarks."""
    pts_head = np.array(
        [
            [0.0, 0.0, -100.0],    # Nose tip (1)
            [0.0, 160.0, -10.0],   # Chin (152)
            [-95.0, -95.0, -10.0], # Image-left eye outer corner (33)
            [95.0, -95.0, -10.0],  # Image-right eye outer corner (263)
            [-60.0, 60.0, -10.0],  # Image-left mouth corner (61)
            [60.0, 60.0, -10.0],   # Image-right mouth corner (291)
        ],
        dtype=np.float64,
    )
    rx, ry = np.radians(rx_deg), np.radians(ry_deg)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]])
    rot_y = np.array([[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]])
    posed = (rot_y @ rot_x @ pts_head.T).T + np.array([0.0, 0.0, 900.0])

    focal = float(max(width, height))
    cam = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    proj = (cam @ posed.T).T
    pts_6 = proj[:, :2] / proj[:, 2:3]

    full_pts = np.zeros((478, 2), dtype=np.float64)
    for lm_id, xy in zip(_POSE_LANDMARK_IDS, pts_6, strict=True):
        full_pts[lm_id] = xy
    return full_pts


def test_solvepnp_head_pose_directions_and_pitch_stability() -> None:
    w, h = 720, 1280
    neutral = estimate_head_pose_angles(_project_pose_landmarks(0.0, 0.0, w, h), w, h)
    assert neutral is not None
    neutral_pitch, neutral_yaw = neutral
    assert abs(neutral_pitch) < 15.0
    assert abs(neutral_yaw) < 2.0

    # Deep downward head tilt (rx=+25 deg) must remain valid (no behind-camera flip) and register negative pitch
    deep_down = estimate_head_pose_angles(_project_pose_landmarks(25.0, 0.0, w, h), w, h)
    assert deep_down is not None
    assert deep_down[0] - neutral_pitch < -15.0

    # Simulate un-mirrored camera: subject turns to their left (ry=-18 deg, nose -> image right)
    # and looks down (rx=+15 deg) after an initial neutral baseline.
    poses_unmirrored = [
        estimate_head_pose_angles(_project_pose_landmarks(rx, ry, w, h), w, h, mirrored_video=False)
        for rx, ry in [(0, 0), (0, 0), (0, -8), (0, -18), (8, -10), (16, 0), (5, 0)]
    ]
    assert all(p is not None for p in poses_unmirrored)
    pitches = [p[0] for p in poses_unmirrored if p is not None]
    yaws = [p[1] for p in poses_unmirrored if p is not None]
    ears = [0.30] * len(poses_unmirrored)

    ok_left_down, fail_left_down = verify_action_trajectories(
        [ChallengeAction.TURN_LEFT, ChallengeAction.LOOK_DOWN], ears, yaws, pitches
    )
    assert ok_left_down is True
    assert fail_left_down == []

    # Same un-mirrored turn-left + look-down must NOT falsely pass TURN_RIGHT or LOOK_UP
    ok_opposite, fail_opposite = verify_action_trajectories(
        [ChallengeAction.TURN_RIGHT, ChallengeAction.LOOK_UP], ears, yaws, pitches
    )
    assert ok_opposite is False
    assert set(fail_opposite) == {"CHALLENGE_TURN_RIGHT_NOT_DETECTED", "CHALLENGE_LOOK_UP_NOT_DETECTED"}

    # Horizontally mirrored selfie mode: nose moving image-left (ry=+18 deg) maps to TURN_LEFT
    poses_mirrored = [
        estimate_head_pose_angles(_project_pose_landmarks(rx, ry, w, h), w, h, mirrored_video=True)
        for rx, ry in [(0, 0), (0, 0), (-14, 18), (0, 0), (0, 0)]
    ]
    assert all(p is not None for p in poses_mirrored)
    ok_mirr, fail_mirr = verify_action_trajectories(
        [ChallengeAction.TURN_LEFT, ChallengeAction.LOOK_UP],
        [0.30] * len(poses_mirrored),
        [p[1] for p in poses_mirrored if p is not None],
        [p[0] for p in poses_mirrored if p is not None],
    )
    assert ok_mirr is True
    assert fail_mirr == []


def test_right_and_left_eye_ear_landmarks_measure_vertical_aperture() -> None:
    pts = np.zeros((478, 2), dtype=np.float64)

    # Assign MediaPipe landmarks by anatomical ID so swapped lower-lid indices are caught immediately.
    for dy, closed in [(8.0, False), (1.0, True)]:
        # Subject left eye (image right): corners 362..263, upper (385, 387), lower (380, 373)
        pts[362] = [400.0, 200.0]
        pts[385] = [415.0, 200.0 - dy]
        pts[387] = [435.0, 200.0 - dy]
        pts[263] = [450.0, 200.0]
        pts[380] = [415.0, 200.0 + dy]
        pts[373] = [435.0, 200.0 + dy]

        # Subject right eye (image left): corners 33..133, upper (160, 158), lower (144, 153)
        pts[33] = [100.0, 200.0]
        pts[160] = [115.0, 200.0 - dy]
        pts[158] = [135.0, 200.0 - dy]
        pts[133] = [150.0, 200.0]
        pts[144] = [115.0, 200.0 + dy]
        pts[153] = [135.0, 200.0 + dy]

        left_ear = compute_ear(pts[_LEFT_EYE_IDX])
        right_ear = compute_ear(pts[_RIGHT_EYE_IDX])
        if closed:
            assert left_ear < 0.05
            assert right_ear < 0.05
        else:
            assert abs(left_ear - 0.32) < 1e-6
            assert abs(right_ear - 0.32) < 1e-6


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

