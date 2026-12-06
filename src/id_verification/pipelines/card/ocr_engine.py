"""Persian OCR engine wrapper and layout-adaptive field extractor for Iranian National ID cards."""

from __future__ import annotations

import re
import shutil
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import easyocr
import numpy as np
from rapidfuzz import fuzz

from id_verification.core.runtime import enforce_cpu_runtime
from id_verification.pipelines.card.preprocessor import prepare_numeric_crop_variants
from id_verification.pipelines.card.validators import (
    normalize_digits,
    normalize_persian_text,
    parse_and_normalize_jalali_date,
    validate_iranian_national_id,
)
from id_verification.schemas.common import CardType

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


@dataclass
class OcrLineBox:
    x1: float
    y1: float
    x2: float
    y2: float
    text: str
    confidence: float

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)


# Canonical field label definitions (checked in specific order so longer phrases match first)
_LABEL_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("last_name", ("نام خانوادگی", "خانوادگی", "نام خانواد", "خنوادکی", "عانوادکی", "خاتوادك")),
    ("father_name", ("نام پدر", "نام بدر", "نم بدر", "نا پدر", "نام چچرا", "پدر")),
    ("national_id", ("شماره ملی", "کد ملی", "شماره مل", "نیرملی", "عمرة ملی", "تمارا ملی")),
    ("birth_date", ("تاریخ تولد", "تاریغ تولد", "تولد", "تاریخ")),
    ("birth_cert_no", ("شماره شناسنامه", "شناسنامه", "شناسنامم")),
    ("expiry_date", ("پایان اعتبار", "پاثان اعتبار", "بايان اعتبر", "اعتبار")),
    ("first_name", ("نام", "مام")),
]

_HEADER_NOISE_KEYWORDS = (
    "جمهوری",
    "اسلامی",
    "ایران",
    "هوشمند",
    "کارت",
    "شناسائی",
    "شناسایی",
    "ملی",
)


def _match_label_key(raw_text: str) -> tuple[str | None, str]:
    """
    Detect if `raw_text` contains a known Persian field label.
    Returns `(label_key, remaining_value_text_after_stripping_label)`.
    """
    norm = normalize_persian_text(raw_text)
    if not norm:
        return None, ""

    if ":" in norm or "：" in norm:
        parts = re.split(r"[:：]", norm, maxsplit=1)
        left_part = parts[0].strip()
        right_part = parts[1].strip() if len(parts) > 1 else ""
        for part_idx, candidate in enumerate((left_part, right_part)):
            key = _fuzzy_label_match(candidate)
            if key is not None:
                other = right_part if part_idx == 0 else left_part
                return key, other

    key = _fuzzy_label_match(norm)
    if key is not None:
        return key, ""

    for field_key, variants in _LABEL_PATTERNS:
        for variant in variants:
            if variant in norm and len(norm) > len(variant) + 1:
                remainder = norm.replace(variant, " ").strip(" :：-")
                return field_key, normalize_persian_text(remainder)
    return None, norm


def _fuzzy_label_match(text: str) -> str | None:
    cleaned = normalize_persian_text(text.strip(" :：.-،"))
    if not cleaned or len(cleaned) > 26:
        return None
    for field_key, variants in _LABEL_PATTERNS:
        for variant in variants:
            if cleaned == variant:
                return field_key
            if field_key == "first_name":
                if fuzz.ratio(cleaned, "نام") >= 66 or cleaned in ("نا", "نامء", "تا", "مام"):
                    return field_key
            else:
                score = max(
                    fuzz.ratio(cleaned, variant),
                    fuzz.partial_ratio(cleaned, variant) if len(cleaned) >= 4 else 0,
                )
                if score >= 70:
                    return field_key
    return None


def _box_iou(a: OcrLineBox, b: OcrLineBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1.0, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / max(1.0, area_a + area_b - inter)


def _deduplicate_boxes(boxes: list[OcrLineBox]) -> list[OcrLineBox]:
    """Merge overlapping detections across passes without duplicating words."""
    kept: list[OcrLineBox] = []
    for cand in sorted(boxes, key=lambda b: b.confidence, reverse=True):
        if any(_box_iou(cand, prev) > 0.35 for prev in kept):
            continue
        kept.append(cand)
    return kept


class PersianOcrEngine:
    """Offline Persian OCR engine using EasyOCR (fa) + optional Tesseract (fas) numeric verification."""

    def __init__(
        self,
        model_storage_directory: str | None = None,
        enable_gpu: bool = False,
        use_tesseract_crosscheck: bool = True,
    ) -> None:
        enforce_cpu_runtime()
        _ = enable_gpu  # GPU acceleration is disabled; EasyOCR runs strictly on CPU.
        reader_kwargs: dict[str, Any] = {"gpu": False, "verbose": False}
        if model_storage_directory:
            reader_kwargs["model_storage_directory"] = model_storage_directory
        self._reader = easyocr.Reader(["fa"], **reader_kwargs)
        self._lock = threading.Lock()
        self._tesseract_available = bool(
            use_tesseract_crosscheck and pytesseract is not None and shutil.which("tesseract")
        )

    def detect_lines(self, image_bgr: np.ndarray, low_threshold: bool = False) -> list[OcrLineBox]:
        """Run text detection + recognition across an image."""
        text_ths = 0.42 if low_threshold else 0.55
        low_text = 0.25 if low_threshold else 0.35
        with self._lock:
            results = self._reader.readtext(
                image_bgr,
                detail=1,
                paragraph=False,
                width_ths=0.65,
                text_threshold=text_ths,
                low_text=low_text,
                min_size=6,
            )
        boxes: list[OcrLineBox] = []
        for quad, text, conf in results:
            xs = [float(p[0]) for p in quad]
            ys = [float(p[1]) for p in quad]
            boxes.append(
                OcrLineBox(
                    x1=min(xs),
                    y1=min(ys),
                    x2=max(xs),
                    y2=max(ys),
                    text=str(text).strip(),
                    confidence=float(conf),
                )
            )
        return boxes

    def recognize_crop(
        self,
        crop_bgr: np.ndarray,
        allowlist: str | None = None,
        allow_direct_recognize: bool = True,
        force_both: bool = False,
    ) -> tuple[str, float]:
        """Recognize text inside a focused ROI crop, with optional CRAFT-free recognize()."""
        if crop_bgr is None or crop_bgr.size == 0:
            return "", 0.0
        with self._lock:
            results = self._reader.readtext(
                crop_bgr,
                detail=1,
                paragraph=False,
                allowlist=allowlist,
                width_ths=1.5,
                text_threshold=0.40,
                low_text=0.25,
                min_size=4,
            )
            direct_results: list[Any] = []
            if force_both or (not results and allow_direct_recognize):
                # Bypass CRAFT detector when short words miss heatmap or hyphenated IDs reorder
                direct_results = self._reader.recognize(crop_bgr, detail=1, allowlist=allowlist)

        chosen_list = results
        if direct_results:
            # Prefer direct recognize if readtext was empty or direct has a higher-confidence single string
            if not results:
                chosen_list = direct_results
            else:
                direct_conf = float(np.mean([float(r[2]) for r in direct_results if str(r[1]).strip()] or [0.0]))
                rt_conf = float(np.mean([float(r[2]) for r in results if str(r[1]).strip()] or [0.0]))
                if direct_conf >= rt_conf:
                    chosen_list = direct_results

        if not chosen_list:
            return "", 0.0
        sorted_res = sorted(chosen_list, key=lambda r: min(p[0] for p in r[0]), reverse=True)
        texts = [str(r[1]).strip() for r in sorted_res if str(r[1]).strip()]
        confs = [float(r[2]) for r in sorted_res if str(r[1]).strip()]
        if not texts:
            return "", 0.0
        return " ".join(texts), float(np.mean(confs))

    def tesseract_numeric_crosscheck(self, crop_bgr: np.ndarray) -> str | None:
        """Optional Tesseract (fas) whitelisted numeric pass when system tesseract is installed."""
        if not self._tesseract_available or pytesseract is None:
            return None
        try:
            text = pytesseract.image_to_string(
                crop_bgr,
                lang="fas+eng",
                config="--psm 7 -c tessedit_char_whitelist=۰۱۲۳۴۵۶۷۸۹0123456789/-",
            )
            return text.strip()
        except Exception:
            return None

    def extract_fields_from_card(
        self,
        anchor_bgr: np.ndarray,
        value_bgr: np.ndarray,
        card_type: CardType,
    ) -> dict[str, Any]:
        """
        Layout-adaptive field extraction:
        1. Detect text lines in the card text region (`x >= 0.32w`).
        2. Deduplicate across passes, cluster into horizontal rows, and match Persian field labels.
        3. Fill any missed rows using format-aware vertical row ordering + regex disambiguation.
        4. Run focused value crops + Persian circle-zero (`۰` vs `۵`) visual disambiguation.
        """
        h, w = anchor_bgr.shape[:2]
        text_x_start = int(0.32 * w)
        is_old = card_type == CardType.OLD_PAPER

        anchor_boxes = self.detect_lines(anchor_bgr[:, text_x_start:], low_threshold=is_old)
        value_boxes = (
            anchor_boxes
            if value_bgr is anchor_bgr
            else self.detect_lines(value_bgr[:, text_x_start:], low_threshold=is_old)
        )

        for b in anchor_boxes:
            b.x1 += text_x_start
            b.x2 += text_x_start
        if value_boxes is not anchor_boxes:
            for b in value_boxes:
                b.x1 += text_x_start
                b.x2 += text_x_start

        # Deduplicate overlapping boxes cleanly instead of duplicating words
        combined_boxes = (
            anchor_boxes
            if value_boxes is anchor_boxes
            else _deduplicate_boxes(value_boxes + anchor_boxes)
        )
        rows = _cluster_rows(combined_boxes, row_tol=max(14.0, 0.038 * h))

        labeled_rows: dict[str, dict[str, Any]] = {}
        unlabeled_data_rows: list[dict[str, Any]] = []

        for row in rows:
            row_y = float(np.mean([b.y_center for b in row]))
            if row_y < 0.14 * h:
                continue

            row_rtl = sorted(row, key=lambda b: b.x_center, reverse=True)
            matched_key: str | None = None
            label_left_edge = int(0.79 * w)
            inline_remainder = ""
            value_candidates = row_rtl

            for idx, box in enumerate(row_rtl):
                if box.x_center >= 0.56 * w:
                    key, rem = _match_label_key(box.text)
                    if key is not None:
                        matched_key = key
                        label_left_edge = box.x1
                        inline_remainder = rem
                        value_candidates = row_rtl[idx + 1 :]
                        break

            cleaned_candidates = [
                b for b in value_candidates if not _is_header_noise(b.text) and b.y_center < 0.92 * h
            ]
            row_record = {
                "y_center": row_y,
                "y1": min(b.y1 for b in row),
                "y2": max(b.y2 for b in row),
                "label_left_edge": label_left_edge,
                "inline_remainder": inline_remainder,
                "boxes": cleaned_candidates,
            }

            if matched_key and matched_key not in labeled_rows:
                labeled_rows[matched_key] = row_record
            elif cleaned_candidates:
                unlabeled_data_rows.append(row_record)

        _fill_missing_rows_structurally(
            labeled_rows=labeled_rows,
            unlabeled_rows=unlabeled_data_rows,
            card_type=card_type,
            card_height=h,
            card_width=w,
        )

        extracted: dict[str, dict[str, Any]] = {}
        for field in ("national_id", "first_name", "last_name", "father_name", "birth_date"):
            rec = labeled_rows.get(field)
            if rec is None:
                extracted[field] = {"raw": None, "conf": 0.0}
                continue

            best_text, best_conf = self._extract_best_row_value(
                value_bgr=value_bgr,
                row_record=rec,
                field=field,
                card_width=w,
                card_height=h,
                card_type=card_type,
            )
            extracted[field] = {"raw": best_text, "conf": round(best_conf, 3)}

        return {
            "fields": extracted,
            "detected_ocr_lines": [b.text for b in combined_boxes],
        }

    def _extract_best_row_value(
        self,
        value_bgr: np.ndarray,
        row_record: dict[str, Any],
        field: str,
        card_width: int,
        card_height: int,
        card_type: CardType,
    ) -> tuple[str | None, float]:
        candidates: list[tuple[str, float]] = []

        inline = row_record.get("inline_remainder", "").strip()
        if inline:
            candidates.append((inline, 0.72))

        boxes: list[OcrLineBox] = row_record.get("boxes", [])
        if boxes:
            # Sort right-to-left for Persian words, left-to-right for numeric fields
            ordered = sorted(
                boxes,
                key=lambda b: b.x1,
                reverse=(field not in ("national_id", "birth_date")),
            )
            joined = " ".join(b.text for b in ordered if b.text)
            conf = float(np.mean([b.confidence for b in ordered]))
            if joined:
                candidates.append((joined, conf))

        y1 = max(0, int(row_record["y1"] - 0.016 * card_height))
        y2 = min(card_height, int(row_record["y2"] + 0.016 * card_height))
        x1 = int(0.36 * card_width)
        label_left = int(row_record.get("label_left_edge", int(0.79 * card_width)))
        x2 = max(x1 + 40, min(card_width, label_left - 6))
        if boxes:
            # Avoid left-side laminate smudges by tightening x1 near detected value boxes
            x1 = max(x1, int(min(b.x1 for b in boxes) - 42))
            x2 = max(x1 + 40, min(x2, int(max(b.x2 for b in boxes) + 28)))
        crop = value_bgr[y1:y2, x1:x2]

        if field in ("national_id", "birth_date"):
            allowlist = (
                "۰۱۲۳۴۵۶۷۸۹0123456789-"
                if field == "national_id"
                else "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩0123456789/"
            )
            for variant in prepare_numeric_crop_variants(crop):
                txt, c = self.recognize_crop(variant, allowlist=allowlist, force_both=True)
                if txt:
                    candidates.append((txt, c))
                # Also collect direct recognize explicitly so hyphenated IDs aren't overwritten by readtext
                with self._lock:
                    d_res = self._reader.recognize(variant, detail=1, allowlist=allowlist)
                if d_res:
                    d_txt = " ".join(str(r[1]).strip() for r in d_res if str(r[1]).strip())
                    d_conf = float(np.mean([float(r[2]) for r in d_res if str(r[1]).strip()] or [0.0]))
                    if d_txt:
                        candidates.append((d_txt, d_conf))
                tess_txt = self.tesseract_numeric_crosscheck(variant)
                if tess_txt:
                    candidates.append((tess_txt, 0.80))

            return _select_best_numeric_candidate(candidates, crop, field)

        if crop.size > 0:
            ch, cw = crop.shape[:2]
            up = cv2.resize(crop, (cw * 2, ch * 2), interpolation=cv2.INTER_CUBIC)
            # Tighter crop around detected boxes if available to prevent adjacent-row bleed
            if boxes:
                bx1 = max(0, int(min(b.x1 for b in boxes) - 12))
                bx2 = min(card_width, int(max(b.x2 for b in boxes) + 12))
                tight = value_bgr[y1:y2, bx1:bx2]
                if tight.size > 0:
                    th, tw = tight.shape[:2]
                    t_up = cv2.resize(tight, (tw * 2, th * 2), interpolation=cv2.INTER_CUBIC)
                    txt_t, c_t = self.recognize_crop(t_up)
                    if txt_t:
                        candidates.append((txt_t, c_t))
            else:
                txt, c = self.recognize_crop(up)
                if txt:
                    candidates.append((txt, c))

        if not candidates:
            return None, 0.0

        best_txt = None
        best_score = -1.0
        best_conf = 0.0
        for raw_txt, conf in candidates:
            cleaned = normalize_persian_text(raw_txt, strip_non_persian=True)
            if re.search(r"[0-9۰-۹٠-٩]", cleaned):
                cleaned = re.sub(r"[0-9۰-۹٠-٩]", "", cleaned).strip()
            if not cleaned or len(re.sub(r"\s+", "", cleaned)) < 2:
                continue
            # Prefer high-confidence cleaner strings; on old cards multi-word surnames like "فخری زاده مهابادی" score higher
            word_bonus = 0.05 * min(3, len(cleaned.split())) if card_type == CardType.OLD_PAPER else 0.0
            rank_score = conf + word_bonus
            if rank_score > best_score:
                best_score = rank_score
                best_txt = cleaned
                best_conf = conf

        return best_txt, best_conf


def _detect_small_circle_zero_xfracs(crop_bgr: np.ndarray) -> list[float]:
    """
    Identify horizontal fractional centers [0..1] of small-circle Persian zeros (`۰`)
    so EasyOCR Arabic-digit confusion (`۰` -> `٥`/`5`) can be disambiguated deterministically.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return []
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    # Trim empty left/right margins via Otsu ink projection
    _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(bin_inv)
    comps: list[tuple[int, int, int, int, float]] = []
    for i in range(1, n_labels):
        x, y, cw, ch, area = stats[i]
        if area < 15 or ch < 5 or cw < 5:
            continue
        comps.append((int(x), int(y), int(cw), int(ch), float(centroids[i][0])))

    if len(comps) < 3:
        return []

    tall_h = float(np.percentile([c[3] for c in comps], 85))
    if tall_h < 10.0:
        return []

    min_x = min(c[0] for c in comps)
    max_x = max(c[0] + c[2] for c in comps)
    span = max(1.0, float(max_x - min_x))

    zero_fracs: list[float] = []
    for _x, _y, cw, ch, cx in comps:
        ratio_h = ch / tall_h
        aspect = cw / float(ch)
        # Small-circle Persian zero `۰` is ~40-68% of tall digit height and roughly circular
        if 0.36 <= ratio_h <= 0.68 and 0.65 <= aspect <= 1.45:
            zero_fracs.append((cx - min_x) / span)
    return zero_fracs


def _generate_zero_disambiguated_nids(raw_txt: str, zero_fracs: list[float]) -> list[str]:
    """Generate candidate 10-digit strings flipping `5`->`0` only at visually verified small-circle positions."""
    ascii_str = normalize_digits(raw_txt)
    # Handle cases where leading digit got split into "257533 5855" -> join fragments
    digits_only = re.sub(r"\D", "", ascii_str)
    if len(digits_only) != 10:
        # Also try reversing word-token order when EasyOCR RTL split two numeric halves
        tokens = [re.sub(r"\D", "", t) for t in ascii_str.split() if re.sub(r"\D", "", t)]
        if len(tokens) == 2 and len("".join(reversed(tokens))) == 10:
            digits_only = "".join(reversed(tokens))
        else:
            return [raw_txt]

    if "5" not in digits_only:
        return [digits_only]

    five_indices = [i for i, ch in enumerate(digits_only) if ch == "5"]
    if not zero_fracs:
        return [digits_only]

    # Map small-circle visual positions onto digit indices 0..9
    flip_indices: set[int] = set()
    for zf in zero_fracs:
        est = zf * 9.0
        nearest = min(five_indices, key=lambda idx: abs(idx - est))
        if abs(nearest - est) <= 1.25:
            flip_indices.add(nearest)

    out_variants = [digits_only]
    if flip_indices:
        chars = list(digits_only)
        for idx in flip_indices:
            chars[idx] = "0"
        out_variants.append("".join(chars))
    return out_variants


def _repair_birth_date_text(raw_txt: str, zero_fracs: list[float]) -> list[str]:
    """Recover Jalali date slashes misread as '7'/'1' and Persian '۰' misread as '5'."""
    ascii_txt = normalize_digits(raw_txt).strip()
    variants = [ascii_txt]

    # Fix split-digit ordering like "1 1378/57/2" -> "1378/57/21"
    tokens = ascii_txt.split()
    if len(tokens) == 2 and len(tokens[0]) == 1 and "/" in tokens[1]:
        variants.append(tokens[1] + tokens[0])
    if len(tokens) == 2 and len(tokens[1]) == 1 and "/" in tokens[0]:
        variants.append(tokens[0] + tokens[1])

    # Fix slanted '/' slashes read as '7', '1', or '8' inside 10-char strings (e.g. "1378757721", "8340101801")
    digits_only = re.sub(r"\D", "", ascii_txt)
    if len(digits_only) == 10 and digits_only[4] in ("7", "1", "8") and digits_only[7] in ("7", "1", "8"):
        y_cand = digits_only[:4]
        if y_cand[0] in ("6", "8", "7", "5") and y_cand[1] in ("2", "3", "4"):
            y_cand = "1" + y_cand[1:]
        if y_cand[:2] in ("13", "14"):
            variants.append(f"{y_cand}/{digits_only[5:7]}/{digits_only[8:10]}")

    expanded: list[str] = []
    for v in variants:
        expanded.append(v)
        m = re.search(r"(\d{4})\s*[/\-\\|.]\s*(\d{2})\s*[/\-\\|.]\s*(\d{1,2})", v)
        if m:
            y_s, m_s, d_s = m.groups()
            if len(d_s) == 1:
                d_s = "0" + d_s
            if y_s[0] in ("6", "8", "7", "5") and y_s[1] in ("2", "3", "4"):
                y_s = "1" + y_s[1:]
            # Month tens > 1 with '5' (e.g. '57') or day tens > 3 with '5' is Persian '۰' -> '0'
            if m_s[0] == "5":
                m_s = "0" + m_s[1]
            if d_s[0] == "5":
                d_s = "0" + d_s[1]
            if y_s.startswith("145"):
                y_s = "140" + y_s[3]
            if zero_fracs and y_s[3] == "5" and any(0.28 <= zf <= 0.50 for zf in zero_fracs):
                y_s = y_s[:3] + "0"
            expanded.append(f"{y_s}/{m_s}/{d_s}")
    return expanded


def _select_best_numeric_candidate(
    candidates: list[tuple[str, float]],
    crop_bgr: np.ndarray,
    field: str,
) -> tuple[str | None, float]:
    if not candidates:
        return None, 0.0

    zero_fracs = _detect_small_circle_zero_xfracs(crop_bgr)
    best_raw = None
    best_score = -1.0
    best_conf = 0.0

    for raw_txt, conf in candidates:
        variants = (
            _generate_zero_disambiguated_nids(raw_txt, zero_fracs)
            if field == "national_id"
            else _repair_birth_date_text(raw_txt, zero_fracs)
        )
        for v_idx, variant in enumerate(variants):
            if field == "national_id":
                res = validate_iranian_national_id(variant)
                # Prefer visually zero-corrected Mod-11 match when visual evidence exists
                visual_bonus = 0.25 if (v_idx > 0 and res.is_valid) else 0.0
                bonus = (1.5 if res.is_valid else (0.3 if res.normalized and len(res.normalized) == 10 else 0.0)) + visual_bonus
                score = conf + bonus
                if score > best_score:
                    best_score = score
                    best_raw = variant
                    best_conf = max(conf, 0.88 if res.is_valid else conf)
            else:
                res_dt = parse_and_normalize_jalali_date(variant)
                bonus = 1.5 if res_dt.is_valid else 0.0
                score = conf + bonus
                if score > best_score:
                    best_score = score
                    best_raw = variant
                    best_conf = max(conf, 0.88 if res_dt.is_valid else conf)

    return best_raw, best_conf


def _is_header_noise(text: str) -> bool:
    norm = normalize_persian_text(text)
    if not norm:
        return True
    return (
        any(kw in norm for kw in _HEADER_NOISE_KEYWORDS)
        and len(norm) < 28
        and any(title in norm for title in ("جمهوری", "اسلامی", "هوشمند", "کارت", "شناسائی", "شناسایی"))
    )


def _cluster_rows(boxes: list[OcrLineBox], row_tol: float) -> list[list[OcrLineBox]]:
    if not boxes:
        return []
    sorted_boxes = sorted(boxes, key=lambda b: b.y_center)
    rows: list[list[OcrLineBox]] = []
    row_y_means: list[float] = []

    for box in sorted_boxes:
        placed = False
        for idx, mean_y in enumerate(row_y_means):
            if abs(box.y_center - mean_y) <= row_tol:
                rows[idx].append(box)
                row_y_means[idx] = float(np.mean([b.y_center for b in rows[idx]]))
                placed = True
                break
        if not placed:
            rows.append([box])
            row_y_means.append(box.y_center)

    return rows


def _fill_missing_rows_structurally(
    labeled_rows: dict[str, dict[str, Any]],
    unlabeled_rows: list[dict[str, Any]],
    card_type: CardType,
    card_height: int,
    card_width: int,
) -> None:
    """
    Fill any missing field rows using format-specific vertical field order + regex patterns
    so faded/occluded labels still map cleanly without hardcoded pixel coordinates.
    """
    remaining_unlabeled: list[dict[str, Any]] = []
    for row in unlabeled_rows:
        joined = " ".join(b.text for b in row["boxes"])
        ascii_joined = normalize_digits(joined)

        if "national_id" not in labeled_rows:
            nid_check = validate_iranian_national_id(ascii_joined)
            if nid_check.is_valid or re.search(r"\d{3}\s*[-_]\s*\d{6}\s*[-_]\s*\d|\b\d{10}\b", ascii_joined):
                labeled_rows["national_id"] = row
                continue

        if "birth_date" not in labeled_rows:
            dt_check = parse_and_normalize_jalali_date(ascii_joined)
            if dt_check.is_valid:
                year = int(dt_check.normalized[:4]) if dt_check.normalized else 0
                if year <= 1397 or row["y_center"] < 0.72 * card_height:
                    labeled_rows["birth_date"] = row
                    continue

        remaining_unlabeled.append(row)

    expected_order = (
        ["national_id", "first_name", "last_name", "birth_date", "birth_cert_no", "father_name"]
        if card_type == CardType.OLD_PAPER
        else ["national_id", "first_name", "last_name", "father_name", "birth_date", "expiry_date"]
    )

    known_indices = [
        (expected_order.index(k), labeled_rows[k]["y_center"])
        for k in expected_order
        if k in labeled_rows
    ]
    if len(known_indices) < 2:
        return

    idxs = np.array([p[0] for p in known_indices], dtype=np.float64)
    ys = np.array([p[1] for p in known_indices], dtype=np.float64)
    slope, intercept = np.polyfit(idxs, ys, 1)
    if slope <= 15.0:
        return

    for idx, field_name in enumerate(expected_order):
        if field_name in labeled_rows or field_name in ("birth_cert_no", "expiry_date"):
            continue
        pred_y = slope * idx + intercept
        if not (0.14 * card_height <= pred_y <= 0.90 * card_height):
            continue

        best_row = None
        best_dist = 0.48 * slope
        for urow in remaining_unlabeled:
            dist = abs(urow["y_center"] - pred_y)
            if dist < best_dist:
                best_dist = dist
                best_row = urow

        if best_row is not None:
            labeled_rows[field_name] = best_row
            remaining_unlabeled.remove(best_row)
        else:
            half_h = 0.42 * slope
            labeled_rows[field_name] = {
                "y_center": pred_y,
                "y1": max(0.0, pred_y - half_h),
                "y2": min(float(card_height), pred_y + half_h),
                "label_left_edge": int(0.78 * card_width),
                "inline_remainder": "",
                "boxes": [],
            }
