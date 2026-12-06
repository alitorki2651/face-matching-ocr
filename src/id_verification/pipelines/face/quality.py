"""Face image quality evaluation and single-face gating."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from id_verification.core.messages import get_bilingual_error
from id_verification.pipelines.face.detector import DetectedFace
from id_verification.schemas.face import FaceQualityMetrics


@dataclass
class QualityAssessment:
    passed: bool
    metrics: FaceQualityMetrics
    failure_code: str | None = None
    failure_message_en: str | None = None
    failure_message_fa: str | None = None


def _failed_quality(template_key: str, metrics: FaceQualityMetrics) -> QualityAssessment:
    code, msg_en, msg_fa = get_bilingual_error(template_key)
    return QualityAssessment(
        passed=False,
        metrics=metrics,
        failure_code=code,
        failure_message_en=msg_en,
        failure_message_fa=msg_fa,
    )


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
        return _failed_quality("FACE_NOT_DETECTED", FaceQualityMetrics(face_count=0))

    if require_single_face and count > 1:
        primary = detections[0]
        return _failed_quality(
            "MULTIPLE_FACES_DETECTED",
            FaceQualityMetrics(
                face_count=count,
                face_width_px=primary.width,
                face_height_px=primary.height,
                detection_confidence=primary.score,
            ),
        )

    face = detections[0]
    img_h, img_w = image_bgr.shape[:2]
    x1 = max(0, face.x)
    y1 = max(0, face.y)
    x2 = min(img_w, face.x + face.width)
    y2 = min(img_h, face.y + face.height)

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0 or face.width < min_size_px or face.height < min_size_px:
        return _failed_quality(
            "LOW_QUALITY_FACE_TOO_SMALL",
            FaceQualityMetrics(
                face_count=count,
                face_width_px=face.width,
                face_height_px=face.height,
                detection_confidence=face.score,
            ),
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
        return _failed_quality("LOW_QUALITY_FACE_CLIPPED", metrics)

    if blur_var < min_laplacian_var:
        return _failed_quality("LOW_QUALITY_BLURRY", metrics)

    if mean_brightness < min_brightness or mean_brightness > max_brightness:
        return _failed_quality("LOW_QUALITY_LIGHTING", metrics)

    return QualityAssessment(passed=True, metrics=metrics)

