"""Unit tests for card boundary detection, format classification, and guilloche preprocessing."""

from __future__ import annotations

import cv2
import numpy as np

from id_verification.pipelines.card.boundary import localize_and_dewarp_card
from id_verification.pipelines.card.classifier import (
    classify_card_visual,
    refine_card_type_with_ocr,
)
from id_verification.pipelines.card.pipeline import build_validated_extract_response
from id_verification.pipelines.card.preprocessor import suppress_old_card_guilloche
from id_verification.schemas.common import CardType, ExtractionStatus


def test_boundary_localization_warps_card_on_background() -> None:
    # Dark textured table background with bright rectangular card in center
    bg = np.full((900, 1200, 3), 45, dtype=np.uint8)
    card_pts = np.array([[220, 200], [920, 220], [900, 660], [200, 640]], dtype=np.int32)
    cv2.fillPoly(bg, [card_pts], (225, 220, 215))

    loc = localize_and_dewarp_card(bg)
    assert loc.cropped_found is True
    assert loc.warped_bgr.shape[1] >= 900
    assert loc.warped_bgr.shape[0] >= 550


def test_visual_card_classifier_distinguishes_old_and_new() -> None:
    h, w = 630, 1000

    # Synthetic New Smart Card: Iranian flag top-left, gold chip bottom-left, green emblem top-right
    smart = np.full((h, w, 3), 215, dtype=np.uint8)
    smart[25:75, 40:180] = (40, 170, 40)   # green stripe (BGR)
    smart[76:130, 40:180] = (40, 40, 210)  # red stripe (BGR)
    smart[440:560, 50:200] = (30, 180, 220)  # gold chip (BGR)
    smart[30:140, 820:940] = (40, 170, 40)   # top-right emblem
    cls_smart = classify_card_visual(smart)
    assert cls_smart.card_type == CardType.NEW_SMART

    # Synthetic Old Card: intense cyan guilloche on right half, red header top-right, no flag top-left
    old = np.full((h, w, 3), 220, dtype=np.uint8)
    old[120:540, 460:940] = (230, 210, 60)   # cyan BGR
    old[20:105, 650:940] = (40, 40, 215)     # red header
    cls_old = classify_card_visual(old)
    assert cls_old.card_type == CardType.OLD_PAPER

    # OCR refinement confirms
    refined = refine_card_type_with_ocr(cls_old, ["کارت شناسائی ملی", "شماره شناسنامه"])
    assert refined.card_type == CardType.OLD_PAPER


def test_guilloche_suppression_preserves_black_text_over_cyan() -> None:
    img = np.full((360, 600, 3), 235, dtype=np.uint8)
    # Draw cyan security mesh lines
    for x in range(250, 580, 12):
        cv2.line(img, (x, 40), (x + 20, 320), (225, 200, 60), 2)
    # Draw black text stroke on top
    cv2.putText(img, "038-270026-0", (280, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)

    clean_gray_bgr, _ = suppress_old_card_guilloche(img)
    gray = cv2.cvtColor(clean_gray_bgr, cv2.COLOR_BGR2GRAY)
    # Upscaled width >= 1400
    assert gray.shape[1] >= 1400
    # Background + cyan mesh should be bright while dark text pixels inside text ROI stay dark
    assert np.percentile(gray, 80) > 200
    text_roi = gray[250:420, 620:1300]
    assert np.min(text_roi) < 60
    assert np.percentile(text_roi, 3) < 120


def test_build_validated_extract_response_for_request_ocr_data() -> None:
    valid = build_validated_extract_response(
        request_id="req-ok",
        card_type=CardType.NEW_SMART,
        orientation_deg=90,
        portrait_detected=True,
        raw_national_id="۰۴۹۹۳۷۰۸۹۹",
        raw_first_name="علی",
        raw_last_name="ترکی",
        raw_father_name="جواد",
        raw_birth_date="۱۳۷۸/۰۷/۲۱",
        strip_non_persian_names=False,
        emit_unknown_card_error=False,
    )
    assert valid.extraction_status == ExtractionStatus.SUCCESS
    assert valid.national_id == "0499370899"
    assert valid.birth_date == "1378/07/21"
    assert valid.national_id_valid is True
    assert valid.errors == []

    bad_id = build_validated_extract_response(
        request_id="req-bad-id",
        card_type=CardType.UNKNOWN,
        orientation_deg=0,
        portrait_detected=True,
        raw_national_id="0499370898",
        raw_first_name="علی",
        raw_last_name="ترکی",
        raw_father_name="جواد",
        raw_birth_date="1378/07/21",
        strip_non_persian_names=False,
        emit_unknown_card_error=False,
    )
    assert bad_id.national_id_valid is False
    assert bad_id.extraction_status == ExtractionStatus.MANUAL_REVIEW
    assert [e.code for e in bad_id.errors] == ["INVALID_NATIONAL_ID"]
    assert bad_id.errors[0].message_en.strip()
    assert bad_id.errors[0].message_fa.strip()

    missing_many = build_validated_extract_response(
        request_id="req-missing",
        card_type=CardType.UNKNOWN,
        orientation_deg=0,
        portrait_detected=True,
        raw_national_id="0499370899",
        raw_first_name=" ",
        raw_last_name="",
        raw_father_name="",
        raw_birth_date="1378/07/21",
        strip_non_persian_names=False,
        emit_unknown_card_error=False,
    )
    assert missing_many.extraction_status == ExtractionStatus.FAILED
    assert len(missing_many.errors) == 3
    assert all(e.message_en.strip() and e.message_fa.strip() for e in missing_many.errors)
