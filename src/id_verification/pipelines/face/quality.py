"""Face image quality evaluation and single-face gating."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from id_verification.pipelines.face.detector import DetectedFace
from id_verification.schemas.face import FaceQualityMetrics


@dataclass
class QualityAssessment:
    passed: bool
    metrics: FaceQualityMetrics
    failure_code: str | None = None
    failure_message: str | None = None


def assess_face_quality(
    image_bgr: np.ndarray,
    detections: list[DetectedFace],
    min_size_px: int,
    min_laplacian_var: float,
    require_single_face: bool = True,
    min_brightness: float = 35.0,
    max_brightness: float = 235.0,
) -> QualityAssessment:
    """Verify face presence, uniqueness, resolution, sharpness, and lighting."""
    count = len(detections)
    if count == 0:
        return QualityAssessment(
            passed=False,
            metrics=FaceQualityMetrics(face_count=0),
            failure_code="FACE_NOT_DETECTED",
            failure_message="No usable human face detected in the image.",
        )

    if require_single_face and count > 1:
        primary = detections[0]
        return QualityAssessment(
            passed=False,
            metrics=FaceQualityMetrics(
                face_count=count,
                face_width_px=primary.width,
                face_height_px=primary.height,
                detection_confidence=primary.score,
            ),
            failure_code="MULTIPLE_FACES_DETECTED",
            failure_message="Multiple faces detected; submit an image showing only one person.",
        )

    face = detections[0]
    img_h, img_w = image_bgr.shape[:2]
    x1 = max(0, face.x)
    y1 = max(0, face.y)
    x2 = min(img_w, face.x + face.width)
    y2 = min(img_h, face.y + face.height)

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0 or face.width < min_size_px or face.height < min_size_px:
        return QualityAssessment(
            passed=False,
            metrics=FaceQualityMetrics(
                face_count=count,
                face_width_px=face.width,
                face_height_px=face.height,
                detection_confidence=face.score,
            ),
            failure_code="LOW_QUALITY_FACE_TOO_SMALL",
            failure_message="Detected face is too small or far from the camera.",
        )

    # Check if face is severely clipped at image borders
    margin_clip = (
        face.x < -0.15 * face.width
        or face.y < -0.15 * face.height
        or (face.x + face.width) > img_w + 0.15 * face.width
        or (face.y + face.height) > img_h + 0.15 * face.height
    )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))

    metrics = FaceQualityMetrics(
        face_count=count,
        face_width_px=face.width,
        face_height_px=face.height,
        blur_laplacian_var=round(blur_var, 2),
        mean_brightness=round(mean_brightness, 2),
        detection_confidence=round(face.score, 4),
    )

    if margin_clip:
        return QualityAssessment(
            passed=False,
            metrics=metrics,
            failure_code="LOW_QUALITY_FACE_CLIPPED",
            failure_message="Face is partially outside the frame; center your face cleanly.",
        )

    if blur_var < min_laplacian_var:
        return QualityAssessment(
            passed=False,
            metrics=metrics,
            failure_code="LOW_QUALITY_BLURRY",
            failure_message="Face image is too blurry; hold the camera steady.",
        )

    if mean_brightness < min_brightness or mean_brightness > max_brightness:
        return QualityAssessment(
            passed=False,
            metrics=metrics,
            failure_code="LOW_QUALITY_LIGHTING",
            failure_message="Face lighting is too dark or overexposed; use even front lighting.",
        )

    return QualityAssessment(passed=True, metrics=metrics)

