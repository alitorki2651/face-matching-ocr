"""Format-aware image preprocessing for Iranian National ID Cards."""

from __future__ import annotations

import cv2
import numpy as np

from id_verification.schemas.common import CardType


def enhance_smart_card(upright_bgr: np.ndarray) -> np.ndarray:
    """Normalize shadows/lighting and boost contrast on New Smart National ID cards."""
    h, w = upright_bgr.shape[:2]
    proc = upright_bgr
    if w < 1200:
        scale = 1200.0 / float(w)
        proc = cv2.resize(proc, (1200, int(round(h * scale))), interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    return cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)


def suppress_old_card_guilloche(upright_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Enhance Old National ID cards by upscaling and applying soft blue/cyan guilloche lifting
    so black printed Persian text and red labels remain crisp without broken strokes.
    """
    h, w = upright_bgr.shape[:2]
    target_w = max(1500, w)
    if w != target_w:
        scale = target_w / float(w)
        upscaled = cv2.resize(
            upright_bgr,
            (target_w, int(round(h * scale))),
            interpolation=cv2.INTER_LANCZOS4,
        )
    else:
        upscaled = upright_bgr.copy()

    b_ch, g_ch, r_ch = cv2.split(upscaled.astype(np.float32))
    # Soft cyan attenuation: lift blue/cyan pattern pixels toward paper white while preserving dark ink
    cyan_excess = np.maximum(0.0, 0.5 * (b_ch + g_ch) - r_ch)
    ink_weight = np.clip((0.5 * (b_ch + g_ch) - 65.0) / 50.0, 0.0, 1.0)
    lifted = np.clip(
        0.6 * b_ch + 0.4 * g_ch + 1.15 * cyan_excess * ink_weight, 0, 255
    ).astype(np.uint8)
    lifted_bgr = cv2.cvtColor(lifted, cv2.COLOR_GRAY2BGR)

    # Secondary glare-tamed color variant for anchor cross-checking
    lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_lab = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(l_ch)
    color_enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_lab]), cv2.COLOR_LAB2BGR)
    return lifted_bgr, color_enhanced


def prepare_numeric_crop_variants(crop_bgr: np.ndarray) -> list[np.ndarray]:
    """Generate clean upscaled grayscale/binarized variants for digit/date OCR cross-checking."""
    if crop_bgr is None or crop_bgr.size == 0:
        return []
    h, w = crop_bgr.shape[:2]
    scale = max(2.2, 110.0 / max(1.0, float(h)))
    up = cv2.resize(
        crop_bgr,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)

    pad = 16
    variants: list[np.ndarray] = []
    # Raw upscaled crop (avoids introducing CLAHE/Otsu artifacts on clean lifted scans)
    variants.append(cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_REPLICATE))

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(gray)
    padded = cv2.copyMakeBorder(clahe, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    variants.append(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR))

    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_pad = cv2.copyMakeBorder(otsu, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    variants.append(cv2.cvtColor(otsu_pad, cv2.COLOR_GRAY2BGR))
    return variants


def preprocess_card_for_ocr(
    upright_bgr: np.ndarray, card_type: CardType
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(primary_bgr, secondary_bgr)` tuned for the detected card format."""
    if card_type == CardType.OLD_PAPER:
        lifted_bgr, color_enhanced = suppress_old_card_guilloche(upright_bgr)
        return lifted_bgr, lifted_bgr
    enhanced = enhance_smart_card(upright_bgr)
    return enhanced, enhanced
