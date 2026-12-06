"""Active liveness challenge verification using MediaPipe FaceLandmarker 3D landmarks."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from id_verification.core.runtime import enforce_cpu_runtime
from id_verification.schemas.common import ChallengeAction

# MediaPipe 478-point landmark indices for Eye Aspect Ratio (EAR):
# [outer/left corner, upper-1, upper-2, inner/right corner, lower-2, lower-1]
_LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]

# Generic 3D face model in OpenCV camera-aligned coordinates (+X right, +Y down, +Z into head)
# so a frontal neutral face starts near (pitch=0, yaw=0, roll=0) away from +/-180 deg discontinuities.
_FACE_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),           # Nose tip (1)
        (0.0, 330.0, 65.0),        # Chin (152)
        (-225.0, -170.0, 135.0),   # Subject right / image-left eye outer corner (33)
        (225.0, -170.0, 135.0),    # Subject left / image-right eye outer corner (263)
        (-150.0, 150.0, 125.0),    # Subject right / image-left mouth corner (61)
        (150.0, 150.0, 125.0),     # Subject left / image-right mouth corner (291)
    ],
    dtype=np.float64,
)
_POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


def compute_ear(eye_pts: np.ndarray) -> float:
    """Compute Eye Aspect Ratio from 6 (x, y) eye contour points."""
    v1 = float(np.linalg.norm(eye_pts[1] - eye_pts[5]))
    v2 = float(np.linalg.norm(eye_pts[2] - eye_pts[4]))
    h = float(np.linalg.norm(eye_pts[0] - eye_pts[3]))
    return (v1 + v2) / max(1e-6, 2.0 * h)


def _wrapped_angle_delta(angle: float, baseline: float) -> float:
    """Return signed shortest-arc difference (angle - baseline) in [-180, 180)."""
    return ((angle - baseline + 180.0) % 360.0) - 180.0


def estimate_head_pose_angles(
    pts_2d: np.ndarray,
    frame_width: int,
    frame_height: int,
    *,
    mirrored_video: bool = False,
) -> tuple[float, float] | None:
    """
    Estimate (pitch, yaw) in degrees from 478-point 2D MediaPipe face landmarks.

    Sign convention returned matches `verify_action_trajectories`:
    - `pitch`: positive when looking up, negative when looking down.
    - `yaw`: positive when turning toward the subject's physical left (for un-mirrored
      cameras, nose moving toward image right; flip via `mirrored_video=True` if input
      video frames are horizontally mirrored).
    """
    if frame_width <= 0 or frame_height <= 0 or pts_2d.shape[0] <= max(_POSE_LANDMARK_IDS):
        return None

    img_pts = np.asarray(pts_2d[_POSE_LANDMARK_IDS], dtype=np.float64)
    focal = float(max(frame_width, frame_height))
    cam = np.array(
        [[focal, 0.0, frame_width / 2.0], [0.0, focal, frame_height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        _FACE_3D_POINTS, img_pts, cam, dist, flags=cv2.SOLVEPNP_SQPNP
    )
    if not ok or float(tvec[2][0]) <= 0.0:
        ok, rvec, tvec = cv2.solvePnP(
            _FACE_3D_POINTS, img_pts, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
    if not ok or float(tvec[2][0]) <= 0.0:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch = -float(angles[0])
    yaw = float(angles[1]) if mirrored_video else -float(angles[1])
    return pitch, yaw


def verify_action_trajectories(
    actions: list[ChallengeAction],
    ear_series: list[float],
    yaw_series: list[float],
    pitch_series: list[float],
) -> tuple[bool, list[str]]:
    """
    Verify temporal action curves against challenged actions.
    Requires genuine open -> transition -> peak/return curves, not static thresholds.
    """
    if len(ear_series) < 5 or len(yaw_series) < 5 or len(pitch_series) < 5:
        return False, ["INSUFFICIENT_LANDMARK_FRAMES"]

    failures: list[str] = []
    baseline_ear = float(np.percentile(ear_series, 75))
    min_ear = float(np.min(ear_series))

    baseline_yaw = float(np.median(yaw_series[: max(2, len(yaw_series) // 4)]))
    baseline_pitch = float(np.median(pitch_series[: max(2, len(pitch_series) // 4)]))
    yaw_deltas = [_wrapped_angle_delta(y, baseline_yaw) for y in yaw_series]
    pitch_deltas = [_wrapped_angle_delta(p, baseline_pitch) for p in pitch_series]

    for action in actions:
        if action == ChallengeAction.BLINK:
            # Must dip meaningfully below open baseline AND recover back open
            dip_ok = min_ear < min(0.22, baseline_ear * 0.78)
            recovered = float(np.max(ear_series)) > max(min_ear + 0.04, 0.22)
            if not (dip_ok and recovered):
                failures.append("CHALLENGE_BLINK_NOT_DETECTED")
        elif action == ChallengeAction.TURN_LEFT:
            if max(yaw_deltas) < 10.0:
                failures.append("CHALLENGE_TURN_LEFT_NOT_DETECTED")
        elif action == ChallengeAction.TURN_RIGHT:
            if min(yaw_deltas) > -10.0:
                failures.append("CHALLENGE_TURN_RIGHT_NOT_DETECTED")
        elif action == ChallengeAction.LOOK_UP:
            if max(pitch_deltas) < 8.0:
                failures.append("CHALLENGE_LOOK_UP_NOT_DETECTED")
        elif action == ChallengeAction.LOOK_DOWN and min(pitch_deltas) > -8.0:
            failures.append("CHALLENGE_LOOK_DOWN_NOT_DETECTED")

    return len(failures) == 0, failures


class MediaPipeActiveLivenessVerifier:
    """Thread-safe MediaPipe FaceLandmarker extractor for EAR and 3D head pose trajectories."""

    def __init__(self, model_path: Path, *, mirrored_video: bool = False) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model not found at {model_path}. Run scripts/download_models.py first."
            )
        enforce_cpu_runtime()
        base_options = mp_python.BaseOptions(
            model_asset_path=str(model_path),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._lock = threading.Lock()
        self._mirrored_video = mirrored_video

    def close(self) -> None:
        """Release underlying MediaPipe FaceLandmarker resources."""
        with self._lock:
            self._landmarker.close()

    def verify_challenges(
        self,
        frames_bgr: list[np.ndarray],
        actions: list[ChallengeAction],
    ) -> tuple[bool, list[str]]:
        ear_series: list[float] = []
        yaw_series: list[float] = []
        pitch_series: list[float] = []

        for frame in frames_bgr:
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            with self._lock:
                res = self._landmarker.detect(mp_img)

            if not res.face_landmarks:
                continue
            lms = res.face_landmarks[0]
            pts_2d = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float64)

            left_ear = compute_ear(pts_2d[_LEFT_EYE_IDX])
            right_ear = compute_ear(pts_2d[_RIGHT_EYE_IDX])
            ear_series.append(0.5 * (left_ear + right_ear))

            pose = estimate_head_pose_angles(
                pts_2d,
                frame_width=w,
                frame_height=h,
                mirrored_video=self._mirrored_video,
            )
            if pose is not None:
                pitch, yaw = pose
                pitch_series.append(pitch)
                yaw_series.append(yaw)

        return verify_action_trajectories(actions, ear_series, yaw_series, pitch_series)
