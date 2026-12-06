"""Temporal anti-static, 2D-vs-3D motion, and screen-replay forensics for video liveness."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from id_verification.pipelines.face.detector import DetectedFace


@dataclass
class TemporalForensicsResult:
    static_frame_detected: bool
    screen_replay_suspected: bool
    planar_2d_motion_suspected: bool
    temporal_motion_score: float
    landmark_motion_score: float
    moire_energy_ratio: float


def analyze_temporal_forensics(
    frames_bgr: list[np.ndarray],
    frame_faces: list[DetectedFace | None],
    min_temporal_motion: float = 0.0025,
) -> TemporalForensicsResult:
    """
    Detect static still-image videos (e.g., frozen/repeated photo), planar 2D translation
    (waving a printed photo/screen), and high-frequency LCD moire patterns.
    """
    if len(frames_bgr) < 2:
        return TemporalForensicsResult(
            static_frame_detected=True,
            screen_replay_suspected=False,
            planar_2d_motion_suspected=False,
            temporal_motion_score=0.0,
            landmark_motion_score=0.0,
            moire_energy_ratio=0.0,
        )

    gray_frames = [
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_AREA)
        for f in frames_bgr
    ]

    # 1. Global & face-region frame-to-frame pixel variation (catches static photo videos immediately)
    frame_diffs: list[float] = []
    face_diffs: list[float] = []
    for idx in range(1, len(gray_frames)):
        diff = np.abs(gray_frames[idx].astype(np.float32) - gray_frames[idx - 1].astype(np.float32)) / 255.0
        frame_diffs.append(float(np.mean(diff)))

        f_prev = frame_faces[idx - 1]
        f_curr = frame_faces[idx]
        if f_prev is not None and f_curr is not None:
            # Compare normalized 64x64 aligned bounding crop pixel changes
            c_prev = _safe_face_patch(frames_bgr[idx - 1], f_prev)
            c_curr = _safe_face_patch(frames_bgr[idx], f_curr)
            if c_prev is not None and c_curr is not None:
                fdiff = np.abs(c_prev.astype(np.float32) - c_curr.astype(np.float32)) / 255.0
                face_diffs.append(float(np.mean(fdiff)))

    mean_global_diff = float(np.mean(frame_diffs)) if frame_diffs else 0.0
    mean_face_diff = float(np.mean(face_diffs)) if face_diffs else mean_global_diff
    temporal_motion_score = max(mean_global_diff, mean_face_diff)

    # 2. Internal facial landmark non-rigid motion vs rigid translation
    rel_nose_offsets: list[np.ndarray] = []
    eye_mouth_ratios: list[float] = []
    bbox_centers: list[np.ndarray] = []
    h, w = frames_bgr[0].shape[:2]

    for face in frame_faces:
        if face is None:
            continue
        pts = face.landmarks_5pt
        eye_mid = 0.5 * (pts[0] + pts[1])
        mouth_mid = 0.5 * (pts[3] + pts[4])
        inter_ocular = float(np.linalg.norm(pts[1] - pts[0]))
        if inter_ocular < 5.0:
            continue
        # Normalized internal geometry changes under 3D yaw/pitch/expression, NOT under flat 2D pan
        rel_nose = (pts[2] - eye_mid) / inter_ocular
        rel_nose_offsets.append(rel_nose)
        eye_to_mouth = float(np.linalg.norm(mouth_mid - eye_mid)) / inter_ocular
        eye_mouth_ratios.append(eye_to_mouth)
        bbox_centers.append(np.array([(face.x + 0.5 * face.width) / w, (face.y + 0.5 * face.height) / h]))

    if len(rel_nose_offsets) >= 3:
        nose_arr = np.vstack(rel_nose_offsets)
        landmark_motion_score = float(np.mean(np.std(nose_arr, axis=0)) + np.std(eye_mouth_ratios))
    else:
        landmark_motion_score = 0.0

    center_shift_std = float(np.mean(np.std(np.vstack(bbox_centers), axis=0))) if len(bbox_centers) >= 3 else 0.0

    # Static check: practically identical pixels across frames OR completely frozen landmarks
    static_frame_detected = (temporal_motion_score < min_temporal_motion) or (
        len(rel_nose_offsets) >= 4 and landmark_motion_score < 0.0015 and temporal_motion_score < 0.008
    )

    # Planar 2D photo/screen panning check: strong whole-bbox shift without 3D internal geometry shift
    planar_2d_motion_suspected = (
        center_shift_std > 0.035 and landmark_motion_score < 0.008
    )

    # 3. High-frequency periodic screen moire / grid detection via 2D FFT energy ratio
    moire_ratios = [
        _compute_moire_energy_ratio(f, face)
        for f, face in zip(frames_bgr[::3], frame_faces[::3], strict=False)
        if face is not None
    ]
    mean_moire = float(np.mean(moire_ratios)) if moire_ratios else 0.0
    screen_replay_suspected = mean_moire > 0.34

    return TemporalForensicsResult(
        static_frame_detected=static_frame_detected,
        screen_replay_suspected=screen_replay_suspected,
        planar_2d_motion_suspected=planar_2d_motion_suspected,
        temporal_motion_score=round(temporal_motion_score, 5),
        landmark_motion_score=round(landmark_motion_score, 5),
        moire_energy_ratio=round(mean_moire, 4),
    )


def _safe_face_patch(frame_bgr: np.ndarray, face: DetectedFace) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, face.x)
    y1 = max(0, face.y)
    x2 = min(w, face.x + face.width)
    y2 = min(h, face.y + face.height)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)


def _compute_moire_energy_ratio(frame_bgr: np.ndarray, face: DetectedFace) -> float:
    """Measure mid-to-high-frequency periodic spectral spikes typical of LCD screen captures."""
    h, w = frame_bgr.shape[:2]
    pad_x = int(0.25 * face.width)
    pad_y = int(0.25 * face.height)
    x1 = max(0, face.x - pad_x)
    y1 = max(0, face.y - pad_y)
    x2 = min(w, face.x + face.width + pad_x)
    y2 = min(h, face.y + face.height + pad_y)
    if x2 - x1 < 48 or y2 - y1 < 48:
        return 0.0

    gray = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    patch = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch = patch - np.mean(patch)

    fft = np.fft.fftshift(np.fft.fft2(patch))
    mag = np.log1p(np.abs(fft))

    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((yy - 64) ** 2 + (xx - 64) ** 2)
    # Compare high-mid frequency band (where pixel grid moire peaks) vs low-mid facial band
    high_band = mag[(dist >= 22) & (dist <= 56)]
    low_band = mag[(dist >= 4) & (dist < 22)]
    denom = float(np.mean(low_band)) + 1e-6
    return float(np.percentile(high_band, 98) / denom) / 3.0
