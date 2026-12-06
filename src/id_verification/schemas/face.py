"""Pydantic response schemas for face image verification."""

from __future__ import annotations

from pydantic import BaseModel, Field

from id_verification.schemas.common import ErrorDetail, FaceVerificationStatus


class FaceQualityMetrics(BaseModel):
    face_count: int = 0
    face_width_px: int = 0
    face_height_px: int = 0
    blur_laplacian_var: float = 0.0
    mean_brightness: float = 0.0
    detection_confidence: float = 0.0


class VerifyFaceResponse(BaseModel):
    request_id: str
    verified: bool
    match_score: float = Field(default=0.0, ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    review_threshold: float = Field(ge=0.0, le=1.0)
    status: FaceVerificationStatus
    selfie_quality: FaceQualityMetrics = Field(default_factory=FaceQualityMetrics)
    card_portrait_quality: FaceQualityMetrics | None = None
    errors: list[ErrorDetail] = Field(default_factory=list)

