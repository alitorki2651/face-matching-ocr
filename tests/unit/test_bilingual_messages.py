"""Unit tests verifying bilingual (English + Persian) errors and messages across all modules."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from tests.conftest import write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.messages import (
    BIRTH_DATE_REASONS_FA,
    CHALLENGE_FAILURE_REASONS_FA,
    ERROR_CATALOG,
    FIELD_LABELS_FA,
    NATIONAL_ID_REASONS_FA,
    get_bilingual_error,
)
from id_verification.core.security import ChallengeTokenManager
from id_verification.core.storage import ValidatedVideoMetadata
from id_verification.pipelines.card.pipeline import build_validated_extract_response
from id_verification.pipelines.face.detector import DetectedFace
from id_verification.pipelines.face.verifier import CardPortraitEmbedding, FaceVerificationPipeline
from id_verification.pipelines.liveness.pipeline import VideoVerificationPipeline
from id_verification.schemas.common import CardType, ErrorDetail

_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def _has_persian(text: str) -> bool:
    return bool(_PERSIAN_CHAR_RE.search(text))


def _assert_bilingual_error_detail(err: ErrorDetail) -> None:
    dumped = err.model_dump()
    assert "message" not in dumped
    assert err.message_en.strip()
    assert err.message_fa.strip()
    assert _has_persian(err.message_fa)


def test_error_catalog_entries_all_render_english_and_persian() -> None:
    sample_kwargs = {
        "retry_after_seconds": 30,
        "field_name": "national_card_image",
        "max_mb": 10,
        "mime_en": "text/plain",
        "mime_fa": "text/plain",
        "duration": 0.5,
        "min_seconds": 1.5,
        "max_seconds": 15.0,
        "reason_en": "CHECKSUM_MISMATCH",
        "reason_fa": "رقم کنترل کد ملی مطابقت ندارد",
        "confidence": 0.25,
        "threshold": 0.40,
        "consistency": 0.42,
        "failures_en": "CHALLENGE_BLINK_NOT_DETECTED",
        "failures_fa": "پلک زدن تشخیص داده نشد",
    }

    for key in ERROR_CATALOG:
        code, en_msg, fa_msg = get_bilingual_error(key, **sample_kwargs)
        assert code.strip()
        assert en_msg.strip()
        assert fa_msg.strip()
        assert _has_persian(fa_msg), f"Missing Persian script in catalog entry {key}: {fa_msg}"

    for mapping in (
        FIELD_LABELS_FA,
        NATIONAL_ID_REASONS_FA,
        BIRTH_DATE_REASONS_FA,
        CHALLENGE_FAILURE_REASONS_FA,
    ):
        for label_key, fa_val in mapping.items():
            assert fa_val.strip()
            assert _has_persian(fa_val), f"Missing Persian script for {label_key}: {fa_val}"


def test_error_detail_schema_requires_en_and_fa_fields() -> None:
    with pytest.raises(ValidationError):
        ErrorDetail(code="TEST", message_en="English only")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ErrorDetail(code="TEST", message_fa="فقط فارسی")  # type: ignore[call-arg]

    detail = ErrorDetail(code="TEST", message_en="English", message_fa="فارسی")
    _assert_bilingual_error_detail(detail)


def test_card_pipeline_errors_emit_en_and_fa() -> None:
    resp = build_validated_extract_response(
        request_id="req-bilingual-card",
        card_type=CardType.UNKNOWN,
        orientation_deg=0,
        portrait_detected=False,
        raw_national_id="1111111111",
        raw_first_name=None,
        raw_last_name="ترکی",
        raw_father_name="جواد",
        raw_birth_date="1378/08/31",
        raw_confidences={
            "national_id": 0.9,
            "first_name": 0.0,
            "last_name": 0.1,
            "father_name": 0.9,
            "birth_date": 0.9,
        },
        min_confidence=0.4,
        emit_unknown_card_error=True,
    )
    codes = {e.code for e in resp.errors}
    assert codes == {
        "CARD_FORMAT_UNKNOWN",
        "CARD_PORTRAIT_NOT_DETECTED",
        "INVALID_NATIONAL_ID",
        "INVALID_BIRTH_DATE",
        "MISSING_FIELD",
        "LOW_OCR_CONFIDENCE",
    }
    for err in resp.errors:
        _assert_bilingual_error_detail(err)


def test_face_and_video_pipelines_emit_en_and_fa_errors(tmp_path: Path) -> None:
    cfg = Settings(
        app_env="test",
        challenge_signing_key="test-challenge-secret-key-32-bytes",
        liveness_require_active_challenge=True,
    )

    class _StubDetector:
        def __init__(self, dets: list[DetectedFace]) -> None:
            self._dets = dets

        def detect(self, _img: np.ndarray, score_threshold: float | None = None) -> list[DetectedFace]:
            return list(self._dets)

    class _StubEmbedder:
        def __init__(self, vec: np.ndarray) -> None:
            self._vec = vec

        def embed_aligned(self, _aligned: np.ndarray) -> np.ndarray:
            return self._vec

    class _StubPassive:
        def predict_frame_liveness(self, _frame: np.ndarray, _face: DetectedFace) -> float:
            return 0.10

    pts = np.array(
        [[40, 40], [80, 40], [60, 65], [45, 90], [75, 90]],
        dtype=np.float32,
    )
    det = DetectedFace(x=10, y=10, width=100, height=110, score=0.95, landmarks_5pt=pts)
    rng = np.random.default_rng(1)
    textured = rng.integers(50, 200, size=(160, 160, 3), dtype=np.uint8)

    emb_a = np.zeros(512, dtype=np.float32)
    emb_a[0] = 1.0
    emb_b = np.zeros(512, dtype=np.float32)
    emb_b[1] = 1.0
    portrait = CardPortraitEmbedding(
        embedding=emb_a,
        quality=FaceVerificationPipeline(cfg, _StubDetector([det]), _StubEmbedder(emb_a))
        .verify_selfie(textured, None, "init")
        .selfie_quality,
        upright_card_bgr=textured,
    )

    face_pipe_mismatch = FaceVerificationPipeline(cfg, _StubDetector([det]), _StubEmbedder(emb_b))
    res_no_portrait = face_pipe_mismatch.verify_selfie(textured, None, "f-no-portrait")
    assert res_no_portrait.errors[0].code == "CARD_PORTRAIT_NOT_DETECTED"
    _assert_bilingual_error_detail(res_no_portrait.errors[0])

    res_mismatch = face_pipe_mismatch.verify_selfie(textured, portrait, "f-mismatch")
    assert res_mismatch.errors[0].code == "FACE_MISMATCH"
    _assert_bilingual_error_detail(res_mismatch.errors[0])

    chal_mgr = ChallengeTokenManager(cfg.challenge_signing_key)
    vid_pipe = VideoVerificationPipeline(
        settings=cfg,
        face_detector=_StubDetector([det]),
        face_embedder=_StubEmbedder(emb_b),
        passive_antispoof=_StubPassive(),
        active_verifier=None,
        challenge_manager=chal_mgr,
    )
    vid_path = tmp_path / "static.mp4"
    vid_bytes = write_mp4_bytes([textured.copy() for _ in range(12)], fps=12.0, out_path=vid_path)
    meta = ValidatedVideoMetadata(
        mime_type="video/mp4",
        size_bytes=len(vid_bytes),
        duration_seconds=1.0,
        fps=12.0,
        frame_count=12,
        width=160,
        height=160,
    )

    res_missing_chal = vid_pipe.verify_video(vid_path, meta, portrait, "v-no-chal", None)
    assert res_missing_chal.errors[0].code == "CHALLENGE_TOKEN_REQUIRED"
    _assert_bilingual_error_detail(res_missing_chal.errors[0])

    issued = chal_mgr.issue(num_actions=1)
    res_spoof = vid_pipe.verify_video(vid_path, meta, portrait, "v-spoof", issued.challenge_token)
    assert res_spoof.errors
    for err in res_spoof.errors:
        _assert_bilingual_error_detail(err)
