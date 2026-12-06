"""Service orchestration layer coordinating OCR, face verification, video liveness, and sessions."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from id_verification.config import Settings
from id_verification.core.logging import get_logger
from id_verification.core.security import ChallengeTokenManager
from id_verification.core.session_store import EphemeralStore
from id_verification.core.storage import (
    TempStorageManager,
    decode_and_validate_image,
)
from id_verification.pipelines.card.ocr_engine import PersianOcrEngine
from id_verification.pipelines.card.pipeline import NationalCardOcrPipeline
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
from id_verification.schemas.face import FaceQualityMetrics, VerifyFaceResponse
from id_verification.schemas.ocr import ExtractResponse
from id_verification.schemas.verification import CompleteVerificationResponse
from id_verification.schemas.video import ChallengeResponse, VerifyVideoResponse

logger = get_logger(__name__)


@dataclass
class ServiceContainer:
    """Lazy/startup container holding loaded offline models and verification pipelines."""

    settings: Settings
    storage: TempStorageManager
    store: EphemeralStore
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
        store: EphemeralStore,
        storage: TempStorageManager,
        challenge_manager: ChallengeTokenManager,
    ) -> ServiceContainer:
        model_dir = settings.model_dir
        providers = settings.parsed_onnx_providers

        face_detector = YuNetFaceDetector(model_dir / "face_detection_yunet_2023mar.onnx")
        face_embedder = AuraFaceEmbedder(model_dir / "auraface" / "glintr100.onnx", providers=providers)
        ocr_engine = PersianOcrEngine(
            model_storage_directory=settings.easyocr_model_dir or None,
            enable_gpu=settings.enable_gpu,
            use_tesseract_crosscheck=settings.ocr_use_tesseract_crosscheck,
        )
        passive_antispoof = PassiveAntiSpoofEnsemble(
            model_v2_path=model_dir / "MiniFASNetV2.onnx",
            model_v1se_path=model_dir / "MiniFASNetV1SE.onnx",
            providers=providers,
        )
        landmarker_path = model_dir / "face_landmarker.task"
        active_verifier = (
            MediaPipeActiveLivenessVerifier(landmarker_path) if landmarker_path.exists() else None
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
            ephemeral_store=store,
        )
        return cls(
            settings=settings,
            storage=storage,
            store=store,
            challenge_manager=challenge_manager,
            face_detector=face_detector,
            face_embedder=face_embedder,
            ocr_pipeline=ocr_pipeline,
            face_pipeline=face_pipeline,
            video_pipeline=video_pipeline,
        )


class VerificationService:
    """High-level facade used by REST endpoints and async workers."""

    def __init__(self, container: ServiceContainer) -> None:
        self._c = container

    def extract_national_id(
        self,
        card_bytes: bytes,
        request_id: str,
        create_session: bool = False,
    ) -> ExtractResponse:
        card_bgr = decode_and_validate_image(card_bytes, self._c.settings, "national_card_image")
        ocr_res = self._c.ocr_pipeline.process(card_bgr, request_id=request_id)
        resp = ocr_res.response

        if create_session:
            portrait = self._c.face_pipeline.extract_card_portrait(
                ocr_res.upright_card_bgr, already_upright=True
            )
            if portrait is not None:
                session_id = uuid.uuid4().hex
                self._c.store.save_verification_session(
                    session_id,
                    {
                        "portrait_embedding": portrait.embedding.astype(float).tolist(),
                        "portrait_quality": portrait.quality.model_dump(),
                        "card_type": resp.card_type.value,
                    },
                )
                resp.session_id = session_id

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
        card_bytes: bytes | None = None,
        session_id: str | None = None,
    ) -> VerifyFaceResponse:
        selfie_bgr = decode_and_validate_image(face_bytes, self._c.settings, "face_image")
        portrait = self._resolve_portrait(card_bytes=card_bytes, session_id=session_id)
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
        issued = self._c.challenge_manager.issue(num_actions=num_actions)
        return ChallengeResponse(
            challenge_token=issued.challenge_token,
            challenges=issued.challenges,
            challenges_fa=issued.challenges_fa,
            expires_at=issued.expires_at,
            instructions=issued.instructions,
            instructions_fa=issued.instructions_fa,
        )

    def verify_video(
        self,
        video_bytes: bytes,
        request_id: str,
        card_bytes: bytes | None = None,
        session_id: str | None = None,
        challenge_token: str | None = None,
    ) -> VerifyVideoResponse:
        portrait = self._resolve_portrait(card_bytes=card_bytes, session_id=session_id)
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
            liveness_score=resp.liveness_score,
            liveness_passed=resp.liveness_passed,
            status=resp.status.value,
        )
        return resp

    def verify_complete(
        self,
        card_bytes: bytes,
        face_bytes: bytes,
        video_bytes: bytes,
        request_id: str,
        challenge_token: str | None = None,
    ) -> CompleteVerificationResponse:
        card_bgr = decode_and_validate_image(card_bytes, self._c.settings, "national_card_image")
        selfie_bgr = decode_and_validate_image(face_bytes, self._c.settings, "face_image")

        ocr_res = self._c.ocr_pipeline.process(card_bgr, request_id=request_id)
        portrait = self._c.face_pipeline.extract_card_portrait(
            ocr_res.upright_card_bgr, already_upright=True
        )
        face_resp = self._c.face_pipeline.verify_selfie(selfie_bgr, portrait, request_id=request_id)

        with self._c.storage.managed_video_file(video_bytes, self._c.settings) as (video_path, meta):
            video_resp = self._c.video_pipeline.verify_video(
                video_path=video_path,
                metadata=meta,
                portrait=portrait,
                request_id=request_id,
                challenge_token=challenge_token,
            )

        all_errors: list[ErrorDetail] = [
            *ocr_res.response.errors,
            *face_resp.errors,
            *video_resp.errors,
        ]
        overall, verified, manual_review = _compute_overall_decision(
            ocr_res.response, face_resp, video_resp
        )
        logger.info(
            "complete_verification_finished",
            request_id=request_id,
            overall_status=overall.value,
            verified=verified,
            manual_review_required=manual_review,
        )
        return CompleteVerificationResponse(
            request_id=request_id,
            overall_status=overall,
            verified=verified,
            manual_review_required=manual_review,
            ocr=ocr_res.response,
            face_verification=face_resp,
            video_verification=video_resp,
            errors=all_errors,
        )

    def save_job_pending(self, job_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._c.store.save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "PENDING",
                "created_at": now,
                "updated_at": now,
                "result": None,
                "errors": [],
            },
        )

    def save_job_completed(self, job_id: str, result_model: Any, created_at: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._c.store.save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "COMPLETED",
                "created_at": created_at or now,
                "updated_at": now,
                "result": result_model.model_dump(mode="json"),
                "errors": [],
            },
        )

    def save_job_failed(self, job_id: str, error: ErrorDetail, created_at: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._c.store.save_job(
            job_id,
            {
                "job_id": job_id,
                "status": "FAILED",
                "created_at": created_at or now,
                "updated_at": now,
                "result": None,
                "errors": [error.model_dump(mode="json")],
            },
        )

    def _resolve_portrait(
        self,
        card_bytes: bytes | None,
        session_id: str | None,
    ) -> CardPortraitEmbedding | None:
        if session_id:
            sess = self._c.store.get_verification_session(session_id)
            emb = np.asarray(sess["portrait_embedding"], dtype=np.float32)
            qual = FaceQualityMetrics(**sess["portrait_quality"])
            return CardPortraitEmbedding(
                embedding=emb,
                quality=qual,
                upright_card_bgr=np.zeros((1, 1, 3), dtype=np.uint8),
            )
        if card_bytes is not None:
            card_bgr = decode_and_validate_image(card_bytes, self._c.settings, "national_card_image")
            return self._c.face_pipeline.extract_card_portrait(card_bgr, already_upright=False)
        return None


def _compute_overall_decision(
    ocr: ExtractResponse,
    face: VerifyFaceResponse,
    video: VerifyVideoResponse,
) -> tuple[OverallVerificationStatus, bool, bool]:
    """Never auto-approve if OCR, checksum, portrait, face match, or liveness fails."""
    # Hard rejection conditions
    if (
        not ocr.national_id_valid
        or ocr.extraction_status == ExtractionStatus.FAILED
        or face.status == FaceVerificationStatus.NOT_MATCHED
        or video.status
        in (
            VideoVerificationStatus.NOT_MATCHED,
            VideoVerificationStatus.LIVENESS_FAILED,
            VideoVerificationStatus.MULTIPLE_FACES_DETECTED,
        )
    ):
        return OverallVerificationStatus.REJECTED, False, False

    # Verified only when ALL components succeed cleanly
    if (
        ocr.extraction_status == ExtractionStatus.SUCCESS
        and ocr.national_id_valid
        and ocr.portrait_detected
        and face.verified
        and video.verified
        and video.liveness_passed
    ):
        return OverallVerificationStatus.VERIFIED, True, False

    # Borderline OCR confidence, quality issues, or inconclusive matching route to manual review
    return OverallVerificationStatus.MANUAL_REVIEW, False, True
