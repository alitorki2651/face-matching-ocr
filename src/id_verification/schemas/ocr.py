"""Pydantic schemas for National ID OCR input and extraction responses."""

from __future__ import annotations

from pydantic import BaseModel, Field

from id_verification.schemas.common import CardType, ErrorDetail, ExtractionStatus


class OcrDataInput(BaseModel):
    """Caller-supplied National ID OCR fields passed directly in verification requests."""

    national_id: str
    first_name: str
    last_name: str
    father_name: str
    birth_date: str
    card_type: CardType | None = None


class OriginalFieldValues(BaseModel):
    national_id: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    father_name: str | None = None
    birth_date: str | None = None


class FieldConfidences(BaseModel):
    national_id: float = Field(default=0.0, ge=0.0, le=1.0)
    first_name: float = Field(default=0.0, ge=0.0, le=1.0)
    last_name: float = Field(default=0.0, ge=0.0, le=1.0)
    father_name: float = Field(default=0.0, ge=0.0, le=1.0)
    birth_date: float = Field(default=0.0, ge=0.0, le=1.0)


class ExtractResponse(BaseModel):
    request_id: str
    card_type: CardType
    card_orientation_corrected_deg: int = Field(default=0, description="Applied CCW rotation (0/90/180/270).")
    national_id: str | None = Field(default=None, description="Normalized 10-digit English string.")
    first_name: str | None = None
    last_name: str | None = None
    father_name: str | None = None
    birth_date: str | None = Field(default=None, description="Normalized Jalali date YYYY/MM/DD.")
    original_values: OriginalFieldValues = Field(default_factory=OriginalFieldValues)
    field_confidences: FieldConfidences = Field(default_factory=FieldConfidences)
    national_id_valid: bool = False
    portrait_detected: bool = False
    extraction_status: ExtractionStatus
    errors: list[ErrorDetail] = Field(default_factory=list)
