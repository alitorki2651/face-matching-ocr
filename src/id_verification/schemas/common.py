"""Shared enums and error structures for the verification API."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class CardType(str, Enum):
    NEW_SMART = "new_smart"
    OLD_PAPER = "old_paper"
    UNKNOWN = "unknown"


class ExtractionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    FAILED = "FAILED"


class FaceVerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    NOT_MATCHED = "NOT_MATCHED"
    FACE_NOT_DETECTED = "FACE_NOT_DETECTED"
    LOW_QUALITY = "LOW_QUALITY"
    INCONCLUSIVE = "INCONCLUSIVE"


class VideoVerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    NOT_MATCHED = "NOT_MATCHED"
    LIVENESS_FAILED = "LIVENESS_FAILED"
    FACE_NOT_DETECTED = "FACE_NOT_DETECTED"
    VIDEO_QUALITY_INSUFFICIENT = "VIDEO_QUALITY_INSUFFICIENT"
    MULTIPLE_FACES_DETECTED = "MULTIPLE_FACES_DETECTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class OverallVerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class ChallengeAction(str, Enum):
    BLINK = "blink"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    LOOK_UP = "look_up"
    LOOK_DOWN = "look_down"


class ErrorDetail(BaseModel):
    code: str = Field(..., description="Machine-readable error code.")
    message_en: str = Field(..., description="Actionable English error description.")
    message_fa: str = Field(..., description="Actionable Persian error description.")
    field: str | None = Field(default=None, description="Optional affected field or input.")

