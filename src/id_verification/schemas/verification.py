"""Consolidated KYC verification and async job status schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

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


class AsyncJobAcceptedResponse(BaseModel):
    request_id: str
    job_id: str
    status: Literal["PENDING", "PROCESSING"] = "PENDING"
    poll_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["PENDING", "PROCESSING", "COMPLETED", "FAILED"]
    created_at: datetime
    updated_at: datetime
    result: VerifyVideoResponse | CompleteVerificationResponse | None = None
    errors: list[ErrorDetail] = Field(default_factory=list)

