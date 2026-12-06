"""Visual 4-way card orientation detection (0, 90, 180, 270 degrees CCW)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from id_verification.pipelines.face.detector import YuNetFaceDetector


@dataclass
class OrientationResult:
    upright_bgr: np.ndarray
    rotation_ccw_deg: int  # 0, 90, 180, or 270 applied counter-clockwise
    confidence: float


_ROTATIONS: list[tuple[int, int | None]] = [
    (0, None),
    (90, cv2.ROTATE_90_COUNTERCLOCKWISE),
    (180, cv2.ROTATE_180),
    (270, cv2.ROTATE_90_CLOCKWISE),  # Note: ROTATE_90_CLOCKWISE == 270 deg CCW
]


def _score_card_orientation(img_bgr: np.ndarray, detector: YuNetFaceDetector) -> float:
    """
    Score how likely `img_bgr` is the upright readable landscape Iranian National ID orientation.

    On both old and new upright cards:
    - Width > Height (landscape ~1.586:1)
    - Upright portrait face lies in the LEFT half (x_center in [0.08w, 0.44w])
    - Text lines concentrate in the CENTER/RIGHT half (x in [0.42w, 0.94w])
    """
    h, w = img_bgr.shape[:2]
    score = 0.0

    # 1. Strong landscape prior (National ID cards are landscape when upright)
    if w > h * 1.15:
        score += 1.5
    elif h > w * 1.15:
        score -= 1.5

    # 2. Upright face detection on portrait zone (YuNet is strongly sensitive to face orientation)
    faces = detector.detect(img_bgr, score_threshold=0.45)
    for face in faces:
        cx = (face.x + 0.5 * face.width) / float(w)
        cy = (face.y + 0.5 * face.height) / float(h)
        # Eye line should be above nose, nose above mouth for upright portrait
        eyes_y = float(np.mean(face.landmarks_5pt[:2, 1]))
        mouth_y = float(np.mean(face.landmarks_5pt[3:5, 1]))
        upright_landmarks = mouth_y > eyes_y
        if 0.05 <= cx <= 0.45 and 0.12 <= cy <= 0.78 and upright_landmarks:
            score += 3.0 + float(face.score) * 2.0
            break
        if upright_landmarks:
            score += 0.5

    # 3. Structural text-density asymmetry (right half has horizontal text rows; left half has portrait)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.abs(grad_x) + np.abs(grad_y)
    right_density = float(np.mean(edge_mag[:, int(0.45 * w) : int(0.95 * w)]))
    left_density = float(np.mean(edge_mag[:, int(0.05 * w) : int(0.40 * w)]))
    if right_density > left_density * 1.05:
        score += 0.6

    # 4. Top emblem / header color presence (top quarter has green emblem or red header text)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    top_hsv = hsv[: int(0.32 * h), :, :]
    bot_hsv = hsv[int(0.68 * h) :, :, :]

    def _header_chroma(region: np.ndarray) -> float:
        # Green (H 35..90) or Red (H <= 12 or H >= 165) with reasonable saturation
        h_ch, s_ch, v_ch = region[:, :, 0], region[:, :, 1], region[:, :, 2]
        sat_ok = (s_ch > 45) & (v_ch > 40)
        green = sat_ok & (h_ch >= 35) & (h_ch <= 90)
        red = sat_ok & ((h_ch <= 14) | (h_ch >= 165))
        return float(np.mean(green | red))

    top_chroma = _header_chroma(top_hsv)
    bot_chroma = _header_chroma(bot_hsv)
    if top_chroma > bot_chroma:
        score += 0.5

    return score


def correct_card_orientation(
    card_bgr: np.ndarray,
    face_detector: YuNetFaceDetector,
) -> OrientationResult:
    """Evaluate all 4 90-degree rotations and return the upright readable card."""
    best_deg = 0
    best_img = card_bgr
    scores: list[tuple[float, int, np.ndarray]] = []

    for deg_ccw, cv_rot in _ROTATIONS:
        candidate = card_bgr if cv_rot is None else cv2.rotate(card_bgr, cv_rot)
        s = _score_card_orientation(candidate, face_detector)
        scores.append((s, deg_ccw, candidate))

    scores.sort(key=lambda item: item[0], reverse=True)
    best_score, best_deg, best_img = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else 0.0
    margin = max(0.0, best_score - second_score)
    confidence = min(1.0, 0.5 + margin / 4.0)

    # Normalize final canonical landscape width for downstream pipeline
    h, w = best_img.shape[:2]
    if w < 1000:
        scale = 1000.0 / float(w)
        best_img = cv2.resize(
            best_img,
            (1000, int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )

    return OrientationResult(
        upright_bgr=best_img,
        rotation_ccw_deg=best_deg,
        confidence=round(confidence, 3),
    )

