"""End-to-end Iranian National ID Card OCR & validation pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from id_verification.config import Settings
from id_verification.pipelines.card.boundary import localize_and_dewarp_card
from id_verification.pipelines.card.classifier import (
    classify_card_visual,
    refine_card_type_with_ocr,
)
from id_verification.pipelines.card.ocr_engine import PersianOcrEngine
from id_verification.pipelines.card.orientation import correct_card_orientation
from id_verification.pipelines.card.preprocessor import preprocess_card_for_ocr
from id_verification.pipelines.card.validators import (
    normalize_persian_text,
    parse_and_normalize_jalali_date,
    validate_iranian_national_id,
)
from id_verification.pipelines.face.detector import YuNetFaceDetector
from id_verification.schemas.common import CardType, ErrorDetail, ExtractionStatus
from id_verification.schemas.ocr import ExtractResponse, FieldConfidences, OriginalFieldValues


@dataclass
class CardProcessingResult:
    response: ExtractResponse
    upright_card_bgr: np.ndarray


def build_validated_extract_response(
    *,
    request_id: str,
    card_type: CardType,
    orientation_deg: int,
    portrait_detected: bool,
    raw_national_id: str | None,
    raw_first_name: str | None,
    raw_last_name: str | None,
    raw_father_name: str | None,
    raw_birth_date: str | None,
    raw_confidences: dict[str, float] | None = None,
    min_confidence: float | None = None,
    strip_non_persian_names: bool = True,
    emit_unknown_card_error: bool = True,
) -> ExtractResponse:
    """Normalize and validate National ID fields from either OCR output or request payload."""
    errors: list[ErrorDetail] = []

    nid_res = validate_iranian_national_id(raw_national_id)
    dob_res = parse_and_normalize_jalali_date(raw_birth_date)

    raw_first = raw_first_name.strip() or None if raw_first_name else None
    raw_last = raw_last_name.strip() or None if raw_last_name else None
    raw_father = raw_father_name.strip() or None if raw_father_name else None

    norm_first = (
        normalize_persian_text(raw_first, strip_non_persian=strip_non_persian_names) or None
        if raw_first
        else None
    )
    norm_last = (
        normalize_persian_text(raw_last, strip_non_persian=strip_non_persian_names) or None
        if raw_last
        else None
    )
    norm_father = (
        normalize_persian_text(raw_father, strip_non_persian=strip_non_persian_names) or None
        if raw_father
        else None
    )

    if raw_confidences is not None:
        confidences = FieldConfidences(
            national_id=float(raw_confidences.get("national_id", 0.0)),
            first_name=float(raw_confidences.get("first_name", 0.0)),
            last_name=float(raw_confidences.get("last_name", 0.0)),
            father_name=float(raw_confidences.get("father_name", 0.0)),
            birth_date=float(raw_confidences.get("birth_date", 0.0)),
        )
    else:
        confidences = FieldConfidences(
            national_id=1.0 if nid_res.normalized else 0.0,
            first_name=1.0 if norm_first else 0.0,
            last_name=1.0 if norm_last else 0.0,
            father_name=1.0 if norm_father else 0.0,
            birth_date=1.0 if dob_res.normalized else 0.0,
        )

    originals = OriginalFieldValues(
        national_id=nid_res.original_persian,
        first_name=raw_first,
        last_name=raw_last,
        father_name=raw_father,
        birth_date=dob_res.original_persian,
    )

    if emit_unknown_card_error and card_type == CardType.UNKNOWN:
        errors.append(
            ErrorDetail(
                code="CARD_FORMAT_UNKNOWN",
                message="Could not reliably classify card as old or new Iranian National ID format.",
            )
        )
    if not portrait_detected:
        errors.append(
            ErrorDetail(
                code="CARD_PORTRAIT_NOT_DETECTED",
                message="Portrait photo could not be reliably detected on the National ID card.",
            )
        )
    if not nid_res.is_valid:
        errors.append(
            ErrorDetail(
                code="INVALID_NATIONAL_ID",
                field="national_id",
                message=f"National ID failed validation ({nid_res.reason or 'CHECKSUM_MISMATCH'}).",
            )
        )
    if not dob_res.is_valid:
        errors.append(
            ErrorDetail(
                code="INVALID_BIRTH_DATE",
                field="birth_date",
                message=f"Birth date could not be validated ({dob_res.reason or 'UNPARSEABLE'}).",
            )
        )

    required_map = {
        "national_id": (nid_res.normalized, confidences.national_id),
        "first_name": (norm_first, confidences.first_name),
        "last_name": (norm_last, confidences.last_name),
        "father_name": (norm_father, confidences.father_name),
        "birth_date": (dob_res.normalized, confidences.birth_date),
    }
    missing_count = 0
    low_conf_count = 0
    for fname, (val, c_val) in required_map.items():
        if not val:
            missing_count += 1
            errors.append(
                ErrorDetail(
                    code="MISSING_FIELD",
                    field=fname,
                    message=f"Required field '{fname}' could not be read from card.",
                )
            )
        elif min_confidence is not None and c_val < min_confidence:
            low_conf_count += 1
            errors.append(
                ErrorDetail(
                    code="LOW_OCR_CONFIDENCE",
                    field=fname,
                    message=f"OCR confidence for '{fname}' ({c_val:.2f}) is below threshold ({min_confidence:.2f}).",
                )
            )

    if missing_count >= 3:
        status = ExtractionStatus.FAILED
    elif (
        not nid_res.is_valid
        or not dob_res.is_valid
        or not portrait_detected
        or low_conf_count > 0
        or missing_count > 0
    ):
        status = ExtractionStatus.MANUAL_REVIEW if missing_count == 0 else ExtractionStatus.PARTIAL
    else:
        status = ExtractionStatus.SUCCESS

    return ExtractResponse(
        request_id=request_id,
        card_type=card_type,
        card_orientation_corrected_deg=orientation_deg,
        national_id=nid_res.normalized,
        first_name=norm_first,
        last_name=norm_last,
        father_name=norm_father,
        birth_date=dob_res.normalized,
        original_values=originals,
        field_confidences=confidences,
        national_id_valid=nid_res.is_valid,
        portrait_detected=portrait_detected,
        extraction_status=status,
        errors=errors,
    )


class NationalCardOcrPipeline:
    """Modular pipeline: localize -> orient -> classify -> preprocess -> OCR -> validate."""

    def __init__(
        self,
        settings: Settings,
        face_detector: YuNetFaceDetector,
        ocr_engine: PersianOcrEngine,
    ) -> None:
        self._settings = settings
        self._face_detector = face_detector
        self._ocr_engine = ocr_engine

    def process(self, image_bgr: np.ndarray, request_id: str) -> CardProcessingResult:
        # 1. Detect card boundaries & dewarp perspective
        loc = localize_and_dewarp_card(image_bgr)

        # 2. Detect & fix 0/90/180/270 orientation visually
        orient = correct_card_orientation(loc.warped_bgr, self._face_detector)
        upright_bgr = orient.upright_bgr

        # 3. Initial visual card format classification (New Smart vs Old Paper)
        visual_cls = classify_card_visual(upright_bgr)

        # 4. Preprocess based on card type
        anchor_bgr, value_bgr = preprocess_card_for_ocr(upright_bgr, visual_cls.card_type)

        # 5. Anchor-guided OCR extraction
        ocr_out = self._ocr_engine.extract_fields_from_card(
            anchor_bgr=anchor_bgr,
            value_bgr=value_bgr,
            card_type=visual_cls.card_type,
        )

        # 6. Refine card classification with OCR keywords (and re-run if visual class was ambiguous/flipped)
        refined_cls = refine_card_type_with_ocr(visual_cls, ocr_out["detected_ocr_lines"])
        if refined_cls.card_type != visual_cls.card_type and refined_cls.card_type != CardType.UNKNOWN:
            anchor_bgr, value_bgr = preprocess_card_for_ocr(upright_bgr, refined_cls.card_type)
            ocr_out = self._ocr_engine.extract_fields_from_card(
                anchor_bgr=anchor_bgr,
                value_bgr=value_bgr,
                card_type=refined_cls.card_type,
            )

        fields = ocr_out["fields"]

        # 7. Check card portrait detectability
        portrait_faces = self._face_detector.detect(upright_bgr, score_threshold=0.50)
        h, w = upright_bgr.shape[:2]
        portrait_detected = any(
            (f.x + 0.5 * f.width) < 0.55 * w and f.width >= 24 for f in portrait_faces
        )

        # 8. Normalize & validate each extracted field
        resp = build_validated_extract_response(
            request_id=request_id,
            card_type=refined_cls.card_type,
            orientation_deg=orient.rotation_ccw_deg,
            portrait_detected=portrait_detected,
            raw_national_id=fields["national_id"]["raw"],
            raw_first_name=fields["first_name"]["raw"],
            raw_last_name=fields["last_name"]["raw"],
            raw_father_name=fields["father_name"]["raw"],
            raw_birth_date=fields["birth_date"]["raw"],
            raw_confidences={k: float(fields[k]["conf"]) for k in fields},
            min_confidence=self._settings.ocr_min_field_confidence,
            strip_non_persian_names=True,
            emit_unknown_card_error=True,
        )
        return CardProcessingResult(response=resp, upright_card_bgr=upright_bgr)
