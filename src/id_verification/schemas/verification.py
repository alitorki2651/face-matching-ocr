"""Consolidated KYC verification response schema."""

from __future__ import annotations

from pydantic import BaseModel, Field

from id_verification.schemas.common import ErrorDetail, OverallVerificationStatus
from id_verification.schemas.face import VerifyFaceResponse
from id_verification.schemas.ocr import ExtractResponse
from id_verification.schemas.video import VerifyVideoResponse


class CompleteVerificationResponse(BaseModel):
    request_id: str
    overall_status: OverallVerificationStatus
    verified: bool
    manual_review_required: bool = False
    ocr: ExtractResponse | None = None
    face_verification: VerifyFaceResponse | None = None
    video_verification: VerifyVideoResponse | None = None
    errors: list[ErrorDetail] = Field(default_factory=list)
