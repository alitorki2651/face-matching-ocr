"""Real-model integration tests against the provided sample cards, selfies, and video."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest
from tests.conftest import write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.exceptions import VerificationError
from id_verification.core.security import ChallengeTokenManager
from id_verification.core.storage import TempStorageManager
from id_verification.schemas.common import (
    CardType,
    ExtractionStatus,
    FaceVerificationStatus,
    OverallVerificationStatus,
    VideoVerificationStatus,
)
from id_verification.schemas.ocr import OcrDataInput
from id_verification.services.verification_service import ServiceContainer, VerificationService


def _models_ready(model_dir: Path) -> bool:
    required = [
        model_dir / "face_detection_yunet_2023mar.onnx",
        model_dir / "auraface" / "glintr100.onnx",
        model_dir / "MiniFASNetV2.onnx",
        model_dir / "MiniFASNetV1SE.onnx",
    ]
    return all(p.exists() for p in required)


@pytest.fixture(scope="module")
def real_service(project_root: Path, tmp_path_factory: pytest.TempPathFactory) -> VerificationService:
    model_dir = project_root / "models"
    if not _models_ready(model_dir):
        pytest.skip("Offline models not downloaded in ./models; run scripts/download_models.py.")
    cfg = Settings(
        app_env="test",
        model_dir=model_dir,
        temp_dir=tmp_path_factory.mktemp("real_tmp"),
    )
    storage = TempStorageManager(cfg.temp_dir)
    chal = ChallengeTokenManager(cfg.challenge_signing_key)
    container = ServiceContainer.build(cfg, storage, chal)
    return VerificationService(container)


def test_real_new_smart_cards_ocr_and_orientation(
    real_service: VerificationService, project_root: Path
) -> None:
    for fname in ("nationalCard1.jpg", "nationalCard2.jpeg"):
        card_bytes = (project_root / "example_national_cards" / fname).read_bytes()
        res = real_service.extract_national_id(card_bytes, request_id=f"test-{fname}")
        assert res.card_type == CardType.NEW_SMART
        assert res.card_orientation_corrected_deg in (90, 270)
        assert res.portrait_detected is True
        assert res.national_id == "0850207533"
        assert res.national_id_valid is True
        assert res.first_name is not None and "علی" in res.first_name
        assert res.last_name is not None
        assert res.father_name is not None
        assert res.birth_date == "1378/07/21"


def test_real_old_card_ocr_and_checksum(
    real_service: VerificationService, project_root: Path
) -> None:
    card_bytes = (project_root / "example_national_cards" / "nationalCardOld1.jpg").read_bytes()
    res = real_service.extract_national_id(card_bytes, request_id="test-old-card")
    assert res.card_type == CardType.OLD_PAPER
    assert res.card_orientation_corrected_deg == 0
    assert res.portrait_detected is True
    assert res.national_id == "0382700260"
    assert res.national_id_valid is True
    assert res.first_name == "محسن"
    assert res.last_name == "فخری زاده مهابادی"
    assert res.father_name == "حسن"
    assert res.birth_date == "1340/01/01"
    assert res.extraction_status == ExtractionStatus.SUCCESS


def test_real_face_verification_match_and_mismatch(
    real_service: VerificationService, project_root: Path
) -> None:
    smart_card = (project_root / "example_national_cards" / "nationalCard1.jpg").read_bytes()
    old_card = (project_root / "example_national_cards" / "nationalCardOld1.jpg").read_bytes()
    selfie_1 = (project_root / "example_self_images" / "self1.jpg").read_bytes()
    selfie_3 = (project_root / "example_self_images" / "self3.jpg").read_bytes()

    # Genuine person selfies vs New Smart Card
    m1 = real_service.verify_face(selfie_1, request_id="match-1", card_bytes=smart_card)
    assert m1.status == FaceVerificationStatus.VERIFIED
    assert m1.verified is True

    m3 = real_service.verify_face(selfie_3, request_id="match-3", card_bytes=smart_card)
    assert m3.status == FaceVerificationStatus.VERIFIED
    assert m3.verified is True

    # Different person (self1 vs Old Card portrait) must NOT match
    mismatch = real_service.verify_face(selfie_1, request_id="mismatch-old", card_bytes=old_card)
    assert mismatch.verified is False
    assert mismatch.status == FaceVerificationStatus.NOT_MATCHED
    assert mismatch.match_score < m1.match_score


def test_real_live_video_verified_and_static_spoof_rejected(
    real_service: VerificationService, project_root: Path
) -> None:
    smart_card = (project_root / "example_national_cards" / "nationalCard1.jpg").read_bytes()
    live_video = (project_root / "example_self_videos" / "self_verification_1.mp4").read_bytes()

    res_live = real_service.verify_video(live_video, request_id="live-video", card_bytes=smart_card)
    assert res_live.verified is True
    assert res_live.liveness_passed is True
    assert res_live.status == VideoVerificationStatus.VERIFIED

    # Synthetic static photo attack repeating self1.jpg across frames
    self1 = cv2.imread(str(project_root / "example_self_images" / "self1.jpg"))
    assert self1 is not None
    static_vid = write_mp4_bytes([self1.copy() for _ in range(24)], fps=12.0)
    res_static = real_service.verify_video(static_vid, request_id="spoof-static", card_bytes=smart_card)
    assert res_static.verified is False
    assert res_static.liveness_passed is False
    assert res_static.spoof_signals.static_frame_detected is True
    assert res_static.status == VideoVerificationStatus.LIVENESS_FAILED


def test_real_complete_verification_end_to_end(
    real_service: VerificationService, project_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smart_card = (project_root / "example_national_cards" / "nationalCard1.jpg").read_bytes()
    selfie_1 = (project_root / "example_self_images" / "self1.jpg").read_bytes()
    live_video = (project_root / "example_self_videos" / "self_verification_1.mp4").read_bytes()

    def _fail_if_ocr_called(*_args, **_kwargs):
        raise AssertionError("verify_complete must use request OCR data without running OCR pipeline")

    monkeypatch.setattr(real_service._c.ocr_pipeline, "process", _fail_if_ocr_called)

    ocr_data = OcrDataInput(
        national_id="0850207533",
        first_name="علی",
        last_name="ترکی",
        father_name="جواد",
        birth_date="1378/07/21",
        card_type=CardType.NEW_SMART,
    )
    complete = real_service.verify_complete(
        card_bytes=smart_card,
        face_bytes=selfie_1,
        video_bytes=live_video,
        request_id="complete-e2e",
        ocr_data=ocr_data,
    )
    assert complete.verified is True
    assert complete.overall_status == OverallVerificationStatus.VERIFIED
    assert complete.manual_review_required is False
    assert complete.ocr is not None and complete.ocr.national_id == "0850207533"
    assert complete.face_verification is not None and complete.face_verification.verified is True
    assert complete.video_verification is not None and complete.video_verification.liveness_passed is True


def test_real_service_with_liveness_disabled_skips_models_and_checks(
    project_root: Path, tmp_path: Path
) -> None:
    model_dir = project_root / "models"
    if not (
        (model_dir / "face_detection_yunet_2023mar.onnx").exists()
        and (model_dir / "auraface" / "glintr100.onnx").exists()
    ):
        pytest.skip("Face models not downloaded in ./models.")

    cfg = Settings(
        _env_file=None,
        app_env="test",
        model_dir=model_dir,
        temp_dir=tmp_path,
        liveness_enabled=False,
    )
    storage = TempStorageManager(cfg.temp_dir)
    chal = ChallengeTokenManager(cfg.challenge_signing_key)
    container = ServiceContainer.build(cfg, storage, chal)
    assert container.video_pipeline._passive is None
    assert container.video_pipeline._active is None

    service = VerificationService(container)
    with pytest.raises(VerificationError) as exc_info:
        service.issue_liveness_challenge()
    assert exc_info.value.code == "LIVENESS_DISABLED"

    smart_card = (project_root / "example_national_cards" / "nationalCard1.jpg").read_bytes()
    selfie_1 = (project_root / "example_self_images" / "self1.jpg").read_bytes()
    self1_bgr = cv2.imread(str(project_root / "example_self_images" / "self1.jpg"))
    assert self1_bgr is not None
    static_vid = write_mp4_bytes([self1_bgr.copy() for _ in range(24)], fps=12.0)

    res_vid = service.verify_video(static_vid, request_id="vid-liveness-off", card_bytes=smart_card)
    assert res_vid.verified is True
    assert res_vid.status == VideoVerificationStatus.VERIFIED
    assert res_vid.liveness_enabled is False
    assert res_vid.liveness_passed is False
    assert res_vid.liveness_score == 0.0

    ocr_data = OcrDataInput(
        national_id="0850207533",
        first_name="علی",
        last_name="ترکی",
        father_name="جواد",
        birth_date="1378/07/21",
        card_type=CardType.NEW_SMART,
    )
    complete = service.verify_complete(
        card_bytes=smart_card,
        face_bytes=selfie_1,
        video_bytes=None,
        request_id="complete-liveness-off",
        ocr_data=ocr_data,
    )
    assert complete.verified is True
    assert complete.overall_status == OverallVerificationStatus.VERIFIED
    assert complete.video_verification is None

