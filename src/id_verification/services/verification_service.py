"""Service orchestration layer coordinating OCR, face verification, and video liveness."""

from __future__ import annotations

from dataclasses import dataclass

from id_verification.config import Settings
from id_verification.core.exceptions import VerificationError
from id_verification.core.logging import get_logger
from id_verification.core.runtime import enforce_cpu_runtime
from id_verification.core.security import ChallengeTokenManager
from id_verification.core.storage import (
    TempStorageManager,
    decode_and_validate_image,
)
from id_verification.pipelines.card.boundary import localize_and_dewarp_card
from id_verification.pipelines.card.classifier import classify_card_visual
from id_verification.pipelines.card.ocr_engine import PersianOcrEngine
from id_verification.pipelines.card.orientation import correct_card_orientation
from id_verification.pipelines.card.pipeline import (
    NationalCardOcrPipeline,
    build_validated_extract_response,
)
from id_verification.pipelines.face.detector import YuNetFaceDetector
from id_verification.pipelines.face.embedder import AuraFaceEmbedder
from id_verification.pipelines.face.verifier import CardPortraitEmbedding, FaceVerificationPipeline
from id_verification.pipelines.liveness.active import MediaPipeActiveLivenessVerifier
from id_verification.pipelines.liveness.passive import PassiveAntiSpoofEnsemble
from id_verification.pipelines.liveness.pipeline import VideoVerificationPipeline
from id_verification.schemas.common import (
    ErrorDetail,
    ExtractionStatus,
    FaceVerificationStatus,
    OverallVerificationStatus,
    VideoVerificationStatus,
)
from id_verification.schemas.face import VerifyFaceResponse
from id_verification.schemas.ocr import ExtractResponse, OcrDataInput
from id_verification.schemas.verification import CompleteVerificationResponse
from id_verification.schemas.video import ChallengeResponse, VerifyVideoResponse

logger = get_logger(__name__)


@dataclass
class ServiceContainer:
    """Startup container holding loaded offline models and verification pipelines."""

    settings: Settings
    storage: TempStorageManager
    challenge_manager: ChallengeTokenManager
    face_detector: YuNetFaceDetector
    face_embedder: AuraFaceEmbedder
    ocr_pipeline: NationalCardOcrPipeline
    face_pipeline: FaceVerificationPipeline
    video_pipeline: VideoVerificationPipeline

    @classmethod
    def build(
        cls,
        settings: Settings,
        storage: TempStorageManager,
        challenge_manager: ChallengeTokenManager,
    ) -> ServiceContainer:
        enforce_cpu_runtime()
        model_dir = settings.model_dir
        providers = settings.parsed_onnx_providers

        face_detector = YuNetFaceDetector(model_dir / "face_detection_yunet_2023mar.onnx")
        face_embedder = AuraFaceEmbedder(model_dir / "auraface" / "glintr100.onnx", providers=providers)
        ocr_engine = PersianOcrEngine(
            model_storage_directory=settings.easyocr_model_dir or None,
            enable_gpu=settings.enable_gpu,
            use_tesseract_crosscheck=settings.ocr_use_tesseract_crosscheck,
        )
        passive_antispoof = (
            PassiveAntiSpoofEnsemble(
                model_v2_path=model_dir / "MiniFASNetV2.onnx",
                model_v1se_path=model_dir / "MiniFASNetV1SE.onnx",
                providers=providers,
            )
            if settings.liveness_enabled
            else None
        )
        landmarker_path = model_dir / "face_landmarker.task"
        active_verifier = (
            MediaPipeActiveLivenessVerifier(
                landmarker_path,
                mirrored_video=settings.liveness_active_mirrored_video,
            )
            if settings.liveness_enabled and landmarker_path.exists()
            else None
        )

        ocr_pipeline = NationalCardOcrPipeline(settings, face_detector, ocr_engine)
        face_pipeline = FaceVerificationPipeline(settings, face_detector, face_embedder)
        video_pipeline = VideoVerificationPipeline(
            settings=settings,
            face_detector=face_detector,
            face_embedder=face_embedder,
            passive_antispoof=passive_antispoof,
            active_verifier=active_verifier,
            challenge_manager=challenge_manager,
        )
        return cls(
            settings=settings,
            storage=storage,
            challenge_manager=challenge_manager,
            face_detector=face_detector,
            face_embedder=face_embedder,
            ocr_pipeline=ocr_pipeline,
            face_pipeline=face_pipeline,
            video_pipeline=video_pipeline,
        )


class VerificationService:
    """High-level stateless facade used by REST endpoints."""

    def __init__(self, container: ServiceContainer) -> None:
        self._c = container

    def extract_national_id(
        self,
        card_bytes: bytes,
        request_id: str,
    ) -> ExtractResponse:
        card_bgr = decode_and_validate_image(card_bytes, self._c.settings, "national_card_image")
        ocr_res = self._c.ocr_pipeline.process(card_bgr, request_id=request_id)
        resp = ocr_res.response

        logger.info(
            "ocr_extracted",
            request_id=request_id,
            card_type=resp.card_type.value,
            orientation_deg=resp.card_orientation_corrected_deg,
            national_id_valid=resp.national_id_valid,
            portrait_detected=resp.portrait_detected,
            status=resp.extraction_status.value,
        )
        return resp

    def verify_face(
        self,
        face_bytes: bytes,
        request_id: str,
        card_bytes: bytes,
    ) -> VerifyFaceResponse:
        selfie_bgr = decode_and_validate_image(face_bytes, self._c.settings, "face_image")
        portrait = self._extract_portrait_from_card_bytes(card_bytes)
        resp = self._c.face_pipeline.verify_selfie(selfie_bgr, portrait, request_id=request_id)
        logger.info(
            "face_verified",
            request_id=request_id,
            verified=resp.verified,
            match_score=resp.match_score,
            status=resp.status.value,
        )
        return resp

    def issue_liveness_challenge(self, num_actions: int = 2) -> ChallengeResponse:
        if not self._c.settings.liveness_enabled:
            raise VerificationError.from_template("LIVENESS_DISABLED", status_code=400)
        issued = self._c.challenge_manager.issue(num_actions=num_actions)
        return ChallengeResponse(
            challenge_token=issued.challenge_token,
            challenges=issued.challenges,
            challenges_fa=issued.challenges_fa,
            expires_at=issued.expires_at,
            instructions_en=issued.instructions_en,
            instructions_fa=issued.instructions_fa,
        )

    def verify_video(
        self,
        video_bytes: bytes,
        request_id: str,
        card_bytes: bytes,
        challenge_token: str | None = None,
    ) -> VerifyVideoResponse:
        portrait = self._extract_portrait_from_card_bytes(card_bytes)
        with self._c.storage.managed_video_file(video_bytes, self._c.settings) as (video_path, meta):
            resp = self._c.video_pipeline.verify_video(
                video_path=video_path,
                metadata=meta,
                portrait=portrait,
                request_id=request_id,
                challenge_token=challenge_token,
            )
        logger.info(
            "video_verified",
            request_id=request_id,
            verified=resp.verified,
            match_score=resp.match_score,
            liveness_enabled=resp.liveness_enabled,
            liveness_score=resp.liveness_score,
            liveness_passed=resp.liveness_passed,
            status=resp.status.value,
        )
        return resp

    def verify_complete(
        self,
        card_bytes: bytes,
        face_bytes: bytes,
        video_bytes: bytes | None,
        request_id: str,
        ocr_data: OcrDataInput,
        challenge_token: str | None = None,
    ) -> CompleteVerificationResponse:
        card_bgr = decode_and_validate_image(card_bytes, self._c.settings, "national_card_image")
        selfie_bgr = decode_and_validate_image(face_bytes, self._c.settings, "face_image")

        loc = localize_and_dewarp_card(card_bgr)
        orient = correct_card_orientation(loc.warped_bgr, self._c.face_detector)
        upright_card_bgr = orient.upright_bgr
        portrait = self._c.face_pipeline.extract_card_portrait(
            upright_card_bgr, already_upright=True
        )
        card_type = (
            ocr_data.card_type
            if ocr_data.card_type is not None
            else classify_card_visual(upright_card_bgr).card_type
        )
        ocr_resp = build_validated_extract_response(
            request_id=request_id,
            card_type=card_type,
            orientation_deg=orient.rotation_ccw_deg,
            portrait_detected=portrait is not None,
            raw_national_id=ocr_data.national_id,
            raw_first_name=ocr_data.first_name,
            raw_last_name=ocr_data.last_name,
            raw_father_name=ocr_data.father_name,
            raw_birth_date=ocr_data.birth_date,
            strip_non_persian_names=False,
            emit_unknown_card_error=False,
        )
        face_resp = self._c.face_pipeline.verify_selfie(selfie_bgr, portrait, request_id=request_id)

        liveness_enabled = self._c.settings.liveness_enabled
        video_resp: VerifyVideoResponse | None = None
        if video_bytes is not None:
            with self._c.storage.managed_video_file(video_bytes, self._c.settings) as (
                video_path,
                meta,
            ):
                video_resp = self._c.video_pipeline.verify_video(
                    video_path=video_path,
                    metadata=meta,
                    portrait=portrait,
                    request_id=request_id,
                    challenge_token=challenge_token,
                )
        elif liveness_enabled:
            raise ValueError("video_bytes is required when liveness_enabled is True.")

        all_errors: list[ErrorDetail] = [
            *ocr_resp.errors,
            *face_resp.errors,
            *(video_resp.errors if video_resp is not None else []),
        ]
        overall, verified, manual_review = _compute_overall_decision(
            ocr_resp,
            face_resp,
            video_resp,
            liveness_enabled=liveness_enabled,
        )
        logger.info(
            "complete_verification_finished",
            request_id=request_id,
            overall_status=overall.value,
            verified=verified,
            manual_review_required=manual_review,
            liveness_enabled=liveness_enabled,
            video_included=video_resp is not None,
        )
        return CompleteVerificationResponse(
            request_id=request_id,
            overall_status=overall,
            verified=verified,
            manual_review_required=manual_review,
            ocr=ocr_resp,
            face_verification=face_resp,
            video_verification=video_resp,
            errors=all_errors,
        )

    def _extract_portrait_from_card_bytes(self, card_bytes: bytes) -> CardPortraitEmbedding | None:
        card_bgr = decode_and_validate_image(card_bytes, self._c.settings, "national_card_image")
        return self._c.face_pipeline.extract_card_portrait(card_bgr, already_upright=False)


def _compute_overall_decision(
    ocr: ExtractResponse,
    face: VerifyFaceResponse,
    video: VerifyVideoResponse | None,
    *,
    liveness_enabled: bool = True,
) -> tuple[OverallVerificationStatus, bool, bool]:
    """Never auto-approve if OCR, checksum, portrait, face match, or liveness fails."""
    # Hard rejection conditions
    if (
        not ocr.national_id_valid
        or ocr.extraction_status == ExtractionStatus.FAILED
        or face.status == FaceVerificationStatus.NOT_MATCHED
        or (
            video is not None
            and video.status
            in (
                VideoVerificationStatus.NOT_MATCHED,
                VideoVerificationStatus.LIVENESS_FAILED,
                VideoVerificationStatus.MULTIPLE_FACES_DETECTED,
            )
        )
    ):
        return OverallVerificationStatus.REJECTED, False, False

    video_ok = (
        (video is None or video.verified)
        if not liveness_enabled
        else (video is not None and video.verified and video.liveness_passed)
    )

    # Verified only when ALL components succeed cleanly
    if (
        ocr.extraction_status == ExtractionStatus.SUCCESS
        and ocr.national_id_valid
        and ocr.portrait_detected
        and face.verified
        and video_ok
    ):
        return OverallVerificationStatus.VERIFIED, True, False

    # Borderline OCR confidence, quality issues, or inconclusive matching route to manual review
    return OverallVerificationStatus.MANUAL_REVIEW, False, True
