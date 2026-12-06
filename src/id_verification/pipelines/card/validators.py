"""Normalization and validation utilities for Persian text, digits, dates, and Iranian National IDs."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import jdatetime

# Persian (U+06F0..U+06F9) and Arabic-Indic (U+0660..U+0669) digits to ASCII 0-9
_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_ASCII_TO_PERSIAN = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

# Normalize Arabic letter variants commonly emitted by OCR into standard Persian Unicode forms
_PERSIAN_CHAR_TRANS = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ئ": "ئ",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
        "ؤ": "و",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "\u200c": " ",  # normalize ZWNJ for robust comparison/cleanup
        "\u200f": "",
        "\u200e": "",
        "\u0640": "",  # tatweel / kashida
    }
)

_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u06d6-\u06ed]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PERSIAN_NAME_KEEP_RE = re.compile(r"[^\u0600-\u06FF\s]")


def normalize_digits(text: str) -> str:
    """Convert Persian and Arabic-Indic digits to ASCII 0-9."""
    return text.translate(_DIGIT_TRANS)


def to_persian_digits(text: str) -> str:
    """Convert ASCII digits to Persian digits for display preservation."""
    return text.translate(_ASCII_TO_PERSIAN)


def normalize_persian_text(text: str, strip_non_persian: bool = False) -> str:
    """Standardize Arabic/Persian character variants, diacritics, and whitespace."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.translate(_PERSIAN_CHAR_TRANS)
    if strip_non_persian:
        cleaned = _PERSIAN_NAME_KEEP_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


@dataclass
class NationalIdValidationResult:
    normalized: str | None
    original_persian: str | None
    is_valid: bool
    reason: str | None = None


def validate_iranian_national_id(raw_value: str | None) -> NationalIdValidationResult:
    """
    Validate an Iranian 10-digit National ID (Code Melli) using the official Mod-11 algorithm.

    Supports both unseparated 10-digit smart card IDs and hyphenated old card IDs (XXX-XXXXXX-X).
    """
    if not raw_value or not raw_value.strip():
        return NationalIdValidationResult(None, None, False, "EMPTY_NATIONAL_ID")

    original = raw_value.strip()
    ascii_digits = re.sub(r"\D", "", normalize_digits(original))
    if not ascii_digits:
        return NationalIdValidationResult(None, original, False, "NO_DIGITS_FOUND")

    if len(ascii_digits) in (8, 9):
        # Some low-res cards drop leading zeros; pad cautiously but verify checksum
        candidate = ascii_digits.zfill(10)
    elif len(ascii_digits) == 10:
        candidate = ascii_digits
    else:
        return NationalIdValidationResult(ascii_digits, original, False, "INVALID_LENGTH")

    if candidate == candidate[0] * 10:
        return NationalIdValidationResult(candidate, original, False, "REPEATED_DIGITS")

    total = sum(int(candidate[i]) * (10 - i) for i in range(9))
    remainder = total % 11
    expected_check = remainder if remainder < 2 else 11 - remainder
    actual_check = int(candidate[9])
    if actual_check != expected_check:
        return NationalIdValidationResult(candidate, original, False, "CHECKSUM_MISMATCH")

    return NationalIdValidationResult(candidate, original, True, None)


@dataclass
class BirthDateValidationResult:
    normalized: str | None
    original_persian: str | None
    is_valid: bool
    reason: str | None = None


def parse_and_normalize_jalali_date(raw_value: str | None) -> BirthDateValidationResult:
    """Extract and validate a Jalali birth date into YYYY/MM/DD format."""
    if not raw_value or not raw_value.strip():
        return BirthDateValidationResult(None, None, False, "EMPTY_BIRTH_DATE")

    original = raw_value.strip()
    ascii_text = normalize_digits(original)

    # Match YYYY/MM/DD or YYYY-MM-DD or YYYY MM DD or compact 8-digit YYYYMMDD
    match = re.search(r"(\d{4})\s*[/\-\\|.]\s*(\d{1,2})\s*[/\-\\|.]\s*(\d{1,2})", ascii_text)
    if match:
        year_s, month_s, day_s = match.groups()
    else:
        digits_only = re.sub(r"\D", "", ascii_text)
        if len(digits_only) == 8:
            year_s, month_s, day_s = digits_only[:4], digits_only[4:6], digits_only[6:8]
        else:
            return BirthDateValidationResult(None, original, False, "UNPARSEABLE_DATE")

    year, month, day = int(year_s), int(month_s), int(day_s)
    if not (1270 <= year <= 1410):
        return BirthDateValidationResult(f"{year:04d}/{month:02d}/{day:02d}", original, False, "YEAR_OUT_OF_RANGE")

    try:
        jdatetime.date(year, month, day)
    except ValueError:
        return BirthDateValidationResult(f"{year:04d}/{month:02d}/{day:02d}", original, False, "INVALID_JALALI_DATE")

    normalized = f"{year:04d}/{month:02d}/{day:02d}"
    persian_display = to_persian_digits(normalized)
    return BirthDateValidationResult(normalized, persian_display, True, None)

