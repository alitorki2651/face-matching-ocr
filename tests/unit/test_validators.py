"""Unit tests for Persian text, digit, Jalali date, and National ID Mod-11 validation."""

from __future__ import annotations

from id_verification.pipelines.card.validators import (
    normalize_digits,
    normalize_persian_text,
    parse_and_normalize_jalali_date,
    validate_iranian_national_id,
)


def test_digit_normalization_persian_and_arabic() -> None:
    assert normalize_digits("۰۱۲۳۴۵۶۷۸۹") == "0123456789"
    assert normalize_digits("٠١٢٣٤٥٦٧٨٩") == "0123456789"
    assert normalize_digits("۱۳۷۸/٠٧/۲۱") == "1378/07/21"


def test_national_id_checksum_valid_and_invalid() -> None:
    # Known valid Mod-11 examples (smart card style, Persian digits, old hyphenated style)
    r1 = validate_iranian_national_id("۰۴۹۹۳۷۰۸۹۹")
    assert r1.is_valid is True
    assert r1.normalized == "0499370899"
    assert r1.original_persian == "۰۴۹۹۳۷۰۸۹۹"

    # Old card format with hyphens
    r_old = validate_iranian_national_id("۰۳۸-۲۷۰۰۲۶-۰")
    assert r_old.normalized == "0382700260"
    assert r_old.is_valid is True

    # Invalid check digit
    r_bad = validate_iranian_national_id("0499370898")
    assert r_bad.is_valid is False
    assert r_bad.reason == "CHECKSUM_MISMATCH"

    # Repeated digits must be rejected even though Mod-11 formula could match
    r_rep = validate_iranian_national_id("1111111111")
    assert r_rep.is_valid is False
    assert r_rep.reason == "REPEATED_DIGITS"

    # Too long
    r_len = validate_iranian_national_id("123456789012")
    assert r_len.is_valid is False
    assert r_len.reason == "INVALID_LENGTH"


def test_jalali_birth_date_normalization() -> None:
    d1 = parse_and_normalize_jalali_date("۱۳۷۸/۰۷/۲۱")
    assert d1.is_valid is True
    assert d1.normalized == "1378/07/21"
    assert d1.original_persian == "۱۳۷۸/۰۷/۲۱"

    d2 = parse_and_normalize_jalali_date("١٣٤٠-١-١")
    assert d2.is_valid is True
    assert d2.normalized == "1340/01/01"

    # Aban (month 8) has 30 days max in Jalali calendar
    d_bad = parse_and_normalize_jalali_date("1378/08/31")
    assert d_bad.is_valid is False
    assert d_bad.reason == "INVALID_JALALI_DATE"


def test_persian_character_normalization() -> None:
    assert normalize_persian_text("فخري زاده\u200cكريمي") == "فخری زاده کریمی"
    assert normalize_persian_text("  علي   محمدي  ", strip_non_persian=True) == "علی محمدی"

