"""Iranian National ID Card format classifier (New Smart Card vs Old Paper Card)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from id_verification.schemas.common import CardType


@dataclass
class CardClassificationResult:
    card_type: CardType
    confidence: float
    visual_scores: dict[str, float]


def classify_card_visual(upright_bgr: np.ndarray) -> CardClassificationResult:
    """
    Classify an upright card image into `new_smart` vs `old_paper` using visual layout cues:
    - Old Paper Card: intense cyan/blue guilloche mesh on right half (>12% area), red header at top-right,
      no tricolor flag at far top-left.
    - New Smart Card: Iranian tricolor flag at top-left (green above red), green Republic emblem at top-right,
      gold chip at bottom-left, low cyan mesh ratio (<6%).
    """
    h, w = upright_bgr.shape[:2]
    hsv = cv2.cvtColor(upright_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(upright_bgr.astype(np.int16))

    # 1. Right-half cyan/blue guilloche intensity (dominant marker of Old Card)
    right_slice = slice(int(0.45 * w), int(0.95 * w))
    mid_slice = slice(int(0.18 * h), int(0.86 * h))
    cyan_diff = np.maximum(0, b[mid_slice, right_slice] - r[mid_slice, right_slice])
    rh_hsv = hsv[mid_slice, right_slice]
    cyan_mask = (
        (rh_hsv[:, :, 1] > 40)
        & (rh_hsv[:, :, 0] >= 85)
        & (rh_hsv[:, :, 0] <= 122)
        & (cyan_diff > 18)
    )
    right_cyan_ratio = float(np.mean(cyan_mask))

    # 2. Top-left Iranian flag (green stripe ABOVE red stripe inside x in [0.02w, 0.18w])
    tl_hsv = hsv[int(0.03 * h) : int(0.24 * h), int(0.02 * w) : int(0.18 * w)]
    tl_h, tl_s, tl_v = tl_hsv[:, :, 0], tl_hsv[:, :, 1], tl_hsv[:, :, 2]
    tl_green_mask = (tl_s > 35) & (tl_v > 40) & (tl_h >= 38) & (tl_h <= 92)
    tl_red_mask = (tl_s > 40) & (tl_v > 40) & ((tl_h <= 12) | (tl_h >= 165))
    tl_green = float(np.mean(tl_green_mask))
    tl_red = float(np.mean(tl_red_mask))
    has_tl_flag = False
    if tl_green > 0.02 and tl_red > 0.02:
        gy = float(np.mean(np.where(tl_green_mask)[0]))
        ry = float(np.mean(np.where(tl_red_mask)[0]))
        has_tl_flag = gy < ry

    # 3. Bottom-left smart chip emblem (only relevant when card isn't covered in Old Card guilloche)
    bl_hsv = hsv[int(0.70 * h) : int(0.90 * h), int(0.04 * w) : int(0.24 * w)]
    bl_gold = float(np.mean((bl_hsv[:, :, 1] > 45) & (bl_hsv[:, :, 0] >= 12) & (bl_hsv[:, :, 0] <= 30)))

    # 4. Top-right emblem/header check (New Smart: green emblem; Old: red "کارت شناسائی ملی")
    tr_hsv = hsv[int(0.02 * h) : int(0.20 * h), int(0.66 * w) : int(0.95 * w)]
    tr_h, tr_s = tr_hsv[:, :, 0], tr_hsv[:, :, 1]
    tr_red = float(np.mean((tr_s > 50) & ((tr_h <= 12) | (tr_h >= 166))))
    tr_green = float(np.mean((tr_s > 40) & (tr_h >= 38) & (tr_h <= 92)))

    smart_score = 0.0
    old_score = 0.0

    if right_cyan_ratio > 0.12:
        old_score += 3.0
    elif right_cyan_ratio < 0.05:
        smart_score += 1.4

    if has_tl_flag:
        smart_score += 2.2
    if bl_gold > 0.05 and right_cyan_ratio < 0.12:
        smart_score += 1.0
    if tr_green > tr_red and tr_green > 0.025:
        smart_score += 1.3
    if tr_red > 0.035 and tr_red > tr_green:
        old_score += 1.6

    total = max(1e-6, smart_score + old_score)
    if smart_score >= old_score and smart_score >= 1.2:
        card_type = CardType.NEW_SMART
        conf = smart_score / total
    elif old_score > smart_score and old_score >= 1.2:
        card_type = CardType.OLD_PAPER
        conf = old_score / total
    else:
        card_type = CardType.UNKNOWN
        conf = 0.4

    return CardClassificationResult(
        card_type=card_type,
        confidence=round(min(1.0, conf), 3),
        visual_scores={
            "smart_score": round(smart_score, 3),
            "old_score": round(old_score, 3),
            "right_cyan_ratio": round(right_cyan_ratio, 4),
            "tl_flag_green": round(tl_green, 4),
            "tl_flag_red": round(tl_red, 4),
            "tr_green": round(tr_green, 4),
            "tr_red": round(tr_red, 4),
        },
    )


def refine_card_type_with_ocr(
    visual: CardClassificationResult,
    ocr_lines_text: list[str],
) -> CardClassificationResult:
    """Fuse OCR keyword signals with visual layout classification."""
    joined = " ".join(ocr_lines_text)
    smart_boost = 0.0
    old_boost = 0.0

    if any(kw in joined for kw in ("هوشمند", "پایان اعتبار")):
        smart_boost += 2.2
    if any(kw in joined for kw in ("شناسائی", "شناسایی", "شماره شناسنامه", "شناسنامه")):
        old_boost += 2.5

    smart_total = visual.visual_scores["smart_score"] + smart_boost
    old_total = visual.visual_scores["old_score"] + old_boost
    denom = max(1e-6, smart_total + old_total)

    if smart_total == 0 and old_total == 0:
        return visual

    if smart_total >= old_total:
        return CardClassificationResult(
            card_type=CardType.NEW_SMART,
            confidence=round(smart_total / denom, 3),
            visual_scores={**visual.visual_scores, "smart_total": smart_total, "old_total": old_total},
        )
    return CardClassificationResult(
        card_type=CardType.OLD_PAPER,
        confidence=round(old_total / denom, 3),
        visual_scores={**visual.visual_scores, "smart_total": smart_total, "old_total": old_total},
    )
