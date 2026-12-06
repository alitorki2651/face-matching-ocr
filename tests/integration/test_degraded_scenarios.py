"""Integration tests covering degraded, rotated, distorted, multi-face, and spoof scenarios."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from tests.conftest import encode_jpeg, write_mp4_bytes

from id_verification.config import Settings
from id_verification.core.security import ChallengeTokenManager, SecretCrypto
from id_verification.core.session_store import EphemeralStore
from id_verification.core.storage import TempStorageManager
from id_verification.schemas.common import (
    ExtractionStatus,
    FaceVerificationStatus,
    VideoVerificationStatus,
)
from id_verification.services.verification_service import ServiceContainer, VerificationService


def _models_ready(model_dir: Path) -> bool:
    return (model_dir / "face_detection_yunet_2023mar.onnx").exists() and (
        model_dir / "auraface" / "glintr100.onnx"
    ).exists()


@pytest.fixture(scope="module")
def degraded_service(project_root: Path, tmp_path_factory: pytest.TempPathFactory) -> VerificationService:
    model_dir = project_root / "models"
    if not _models_ready(model_dir):
        pytest.skip("Offline models not downloaded in ./models; run scripts/download_models.py.")
    cfg = Settings(
        app_env="test",
        model_dir=model_dir,
        temp_dir=tmp_path_factory.mktemp("degraded_tmp"),
        encryption_key="degraded-test-encryption-key-32-bytes",
    )
    crypto = SecretCrypto(cfg.encryption_key, app_env=cfg.app_env)
    store = EphemeralStore(crypto=crypto)
    storage = TempStorageManager(cfg.temp_dir)
    chal = ChallengeTokenManager(cfg.challenge_signing_key)
    container = ServiceContainer.build(cfg, store, storage, chal)
    return VerificationService(container)


def test_rotated_180_and_270_cards_still_correct_orientation(
    degraded_service: VerificationService, project_root: Path
) -> None:
    card_path = project_root / "example_national_cards" / "nationalCardOld1.jpg"
    img = cv2.imread(str(card_path))
    assert img is not None

    rot_180 = cv2.rotate(img, cv2.ROTATE_180)
    res_180 = degraded_service.extract_national_id(encode_jpeg(rot_180), request_id="rot-180")
    assert res_180.card_orientation_corrected_deg == 180
    assert res_180.portrait_detected is True

    rot_90_cw = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    res_90 = degraded_service.extract_national_id(encode_jpeg(rot_90_cw), request_id="rot-90")
    assert res_90.card_orientation_corrected_deg == 90
    assert res_90.portrait_detected is True


def test_severely_blurred_and_cropped_card_cannot_auto_succeed(
    degraded_service: VerificationService, project_root: Path
) -> None:
    card_path = project_root / "example_national_cards" / "nationalCardOld1.jpg"
    img = cv2.imread(str(card_path))
    assert img is not None

    blurred = cv2.GaussianBlur(img, (25, 25), 8.0)
    res_blur = degraded_service.extract_national_id(encode_jpeg(blurred), request_id="blur-card")
    assert res_blur.extraction_status != ExtractionStatus.SUCCESS

    # Half-cropped card missing text area
    half = img[:, :220]
    res_crop = degraded_service.extract_national_id(encode_jpeg(half), request_id="crop-card")
    assert res_crop.extraction_status in (ExtractionStatus.FAILED, ExtractionStatus.PARTIAL)


def test_selfie_low_quality_no_face_and_multi_face(
    degraded_service: VerificationService, project_root: Path
) -> None:
    card_bytes = (project_root / "example_national_cards" / "nationalCard1.jpg").read_bytes()
    self1 = cv2.imread(str(project_root / "example_self_images" / "self1.jpg"))
    assert self1 is not None

    # Blurry selfie -> LOW_QUALITY
    blur_self = cv2.GaussianBlur(self1, (35, 35), 10.0)
    res_blur = degraded_service.verify_face(encode_jpeg(blur_self), request_id="blur-self", card_bytes=card_bytes)
    assert res_blur.verified is False
    assert res_blur.status == FaceVerificationStatus.LOW_QUALITY

    # Blank wall / no face -> FACE_NOT_DETECTED
    no_face = np.full((480, 480, 3), 210, dtype=np.uint8)
    res_none = degraded_service.verify_face(encode_jpeg(no_face), request_id="no-face", card_bytes=card_bytes)
    assert res_none.verified is False
    assert res_none.status == FaceVerificationStatus.FACE_NOT_DETECTED

    # Multiple faces side-by-side -> rejected (LOW_QUALITY / MULTIPLE_FACES_DETECTED)
    multi = np.hstack([self1, self1])
    res_multi = degraded_service.verify_face(encode_jpeg(multi), request_id="multi-face", card_bytes=card_bytes)
    assert res_multi.verified is False
    assert res_multi.selfie_quality.face_count >= 2


def test_video_multi_face_and_poor_quality_rejected(
    degraded_service: VerificationService, project_root: Path
) -> None:
    card_bytes = (project_root / "example_national_cards" / "nationalCard1.jpg").read_bytes()
    self1 = cv2.imread(str(project_root / "example_self_images" / "self1.jpg"))
    assert self1 is not None

    # Multi-face video
    small_self = cv2.resize(self1, (320, 480))
    multi_frame = np.hstack([small_self, small_self])
    multi_frames = [multi_frame.copy() for _ in range(24)]
    multi_vid = write_mp4_bytes(multi_frames, fps=12.0)
    res_multi = degraded_service.verify_video(multi_vid, request_id="vid-multi", card_bytes=card_bytes)
    assert res_multi.verified is False
    assert res_multi.status == VideoVerificationStatus.MULTIPLE_FACES_DETECTED

    # Severely blurred video -> VIDEO_QUALITY_INSUFFICIENT
    blur_frame = cv2.GaussianBlur(small_self, (39, 39), 12.0)
    blur_vid = write_mp4_bytes([blur_frame.copy() for _ in range(24)], fps=12.0)
    res_blur = degraded_service.verify_video(blur_vid, request_id="vid-blur", card_bytes=card_bytes)
    assert res_blur.verified is False
    assert res_blur.status in (
        VideoVerificationStatus.VIDEO_QUALITY_INSUFFICIENT,
        VideoVerificationStatus.FACE_NOT_DETECTED,
    )
