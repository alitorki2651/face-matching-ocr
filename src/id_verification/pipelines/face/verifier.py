"""Face portrait extraction and selfie-to-card identity verification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from id_verification.config import Settings
from id_verification.pipelines.card.boundary import localize_and_dewarp_card
from id_verification.pipelines.card.orientation import correct_card_orientation
from id_verification.pipelines.face.detector import (
    DetectedFace,
    YuNetFaceDetector,
    align_face_112,
)
from id_verification.pipelines.face.embedder import AuraFaceEmbedder, cosine_similarity
from id_verification.pipelines.face.quality import assess_face_quality
from id_verification.schemas.common import ErrorDetail, FaceVerificationStatus
from id_verification.schemas.face import FaceQualityMetrics, VerifyFaceResponse


@dataclass
class CardPortraitEmbedding:
    embedding: np.ndarray
    quality: FaceQualityMetrics
    upright_card_bgr: np.ndarray


class FaceVerificationPipeline:
    """Compare a selfie face image against an Iranian National ID card portrait."""

    def __init__(
        self,
        settings: Settings,
        detector: YuNetFaceDetector,
        embedder: AuraFaceEmbedder,
    ) -> None:
        self._settings = settings
        self._detector = detector
        self._embedder = embedder

    def extract_card_portrait(
        self,
        card_bgr: np.ndarray,
        already_upright: bool = False,
    ) -> CardPortraitEmbedding | None:
        """Locate and embed the portrait on a National ID card (old or new)."""
        if not already_upright:
            loc = localize_and_dewarp_card(card_bgr)
            orient = correct_card_orientation(loc.warped_bgr, self._detector)
            upright = orient.upright_bgr
        else:
            upright = card_bgr

        h, w = upright.shape[:2]
        # Card portrait always lies in the left half when upright
        left_half = upright[:, : int(0.55 * w)]
        faces = self._detector.detect(left_half, score_threshold=0.45)
        if not faces:
            faces = self._detector.detect(upright, score_threshold=0.40)
            faces = [f for f in faces if (f.x + 0.5 * f.width) < 0.60 * w]
            source_img = upright
        else:
            source_img = left_half

        if not faces:
            return None

        face = faces[0]
        if face.width < self._settings.card_portrait_min_size_px:
            return None

        aligned = align_face_112(source_img, face.landmarks_5pt)
        embedding = self._embedder.embed_aligned(aligned)

        crop = source_img[
            max(0, face.y) : min(source_img.shape[0], face.y + face.height),
            max(0, face.x) : min(source_img.shape[1], face.x + face.width),
        ]
        blur_var = (
            float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            if crop.size > 0
            else 0.0
        )
        bright = float(np.mean(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))) if crop.size > 0 else 0.0

        quality = FaceQualityMetrics(
            face_count=1,
            face_width_px=face.width,
            face_height_px=face.height,
            blur_laplacian_var=round(blur_var, 2),
            mean_brightness=round(bright, 2),
            detection_confidence=round(face.score, 4),
        )
        return CardPortraitEmbedding(
            embedding=embedding,
            quality=quality,
            upright_card_bgr=upright,
        )

    def verify_selfie(
        self,
        selfie_bgr: np.ndarray,
        portrait: CardPortraitEmbedding | None,
        request_id: str,
    ) -> VerifyFaceResponse:
        """Verify a single selfie image against the extracted card portrait embedding."""
        threshold = self._settings.face_verify_threshold
        review_threshold = self._settings.face_review_threshold

        if portrait is None:
            return VerifyFaceResponse(
                request_id=request_id,
                verified=False,
                match_score=0.0,
                threshold=threshold,
                review_threshold=review_threshold,
                status=FaceVerificationStatus.FACE_NOT_DETECTED,
                errors=[
                    ErrorDetail(
                        code="CARD_PORTRAIT_NOT_DETECTED",
                        field="national_card_image",
                        message="Could not detect a usable portrait on the National ID card.",
                    )
                ],
            )

        detections = self._detector.detect(selfie_bgr, score_threshold=0.60)
        qa = assess_face_quality(
            image_bgr=selfie_bgr,
            detections=detections,
            min_size_px=self._settings.face_min_size_px,
            min_laplacian_var=self._settings.face_min_laplacian_var,
            require_single_face=True,
        )

        if not qa.passed:
            if qa.failure_code == "FACE_NOT_DETECTED":
                status = FaceVerificationStatus.FACE_NOT_DETECTED
            else:
                status = FaceVerificationStatus.LOW_QUALITY
            return VerifyFaceResponse(
                request_id=request_id,
                verified=False,
                match_score=0.0,
                threshold=threshold,
                review_threshold=review_threshold,
                status=status,
                selfie_quality=qa.metrics,
                card_portrait_quality=portrait.quality,
                errors=[
                    ErrorDetail(
                        code=qa.failure_code or "LOW_QUALITY",
                        field="face_image",
                        message=qa.failure_message or "Selfie quality is insufficient.",
                    )
                ],
            )

        selfie_face: DetectedFace = detections[0]
        aligned_selfie = align_face_112(selfie_bgr, selfie_face.landmarks_5pt)
        selfie_emb = self._embedder.embed_aligned(aligned_selfie)
        score = cosine_similarity(portrait.embedding, selfie_emb)

        if score >= threshold:
            status = FaceVerificationStatus.VERIFIED
            verified = True
            errors: list[ErrorDetail] = []
        elif score >= review_threshold:
            status = FaceVerificationStatus.INCONCLUSIVE
            verified = False
            errors = [
                ErrorDetail(
                    code="FACE_MATCH_INCONCLUSIVE",
                    field="face_image",
                    message="Face similarity falls in the borderline manual-review range; submit a clearer front-lit selfie.",
                )
            ]
        else:
            status = FaceVerificationStatus.NOT_MATCHED
            verified = False
            errors = [
                ErrorDetail(
                    code="FACE_MISMATCH",
                    field="face_image",
                    message="Submitted selfie does not match the National ID card portrait.",
                )
            ]

        return VerifyFaceResponse(
            request_id=request_id,
            verified=verified,
            match_score=round(score, 4),
            threshold=threshold,
            review_threshold=review_threshold,
            status=status,
            selfie_quality=qa.metrics,
            card_portrait_quality=portrait.quality,
            errors=errors,
        )

