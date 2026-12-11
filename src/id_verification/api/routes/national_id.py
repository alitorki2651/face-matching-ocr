"""National ID OCR, face verification, liveness challenge, and video verification routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import BeforeValidator

from id_verification.api.dependencies import (
    AuthenticatedClient,
    RequestIdDep,
    ServiceDep,
    SettingsDep,
)
from id_verification.core.storage import read_upload_bounded
from id_verification.schemas.common import CardType
from id_verification.schemas.face import VerifyFaceResponse
from id_verification.schemas.ocr import ExtractResponse, OcrDataInput
from id_verification.schemas.verification import CompleteVerificationResponse
from id_verification.schemas.video import ChallengeResponse, VerifyVideoResponse

router = APIRouter(prefix="/api/v1/national-id", tags=["national-id"])


def _normalize_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


OptionalTextForm = Annotated[str | None, BeforeValidator(_normalize_optional_str), Form()]
OptionalCardTypeForm = Annotated[CardType | None, BeforeValidator(_normalize_optional_str), Form()]


@router.post("/extract", response_model=ExtractResponse)
async def extract_national_id(
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    national_card_image: Annotated[UploadFile, File(...)],
) -> ExtractResponse:
    card_bytes = await read_upload_bounded(
        national_card_image, settings.max_image_bytes, "national_card_image"
    )
    return await run_in_threadpool(
        service.extract_national_id,
        card_bytes=card_bytes,
        request_id=request_id,
    )


@router.post("/verify-face", response_model=VerifyFaceResponse)
async def verify_face(
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    face_image: Annotated[UploadFile, File(...)],
    national_card_image: Annotated[UploadFile, File(...)],
) -> VerifyFaceResponse:
    face_bytes = await read_upload_bounded(face_image, settings.max_image_bytes, "face_image")
    card_bytes = await read_upload_bounded(
        national_card_image, settings.max_image_bytes, "national_card_image"
    )
    return await run_in_threadpool(
        service.verify_face,
        face_bytes=face_bytes,
        request_id=request_id,
        card_bytes=card_bytes,
    )


@router.post("/liveness/challenge", response_model=ChallengeResponse)
async def create_liveness_challenge(
    _client: AuthenticatedClient,
    service: ServiceDep,
    num_actions: Annotated[int, Query(ge=1, le=4)] = 2,
) -> ChallengeResponse:
    return service.issue_liveness_challenge(num_actions=num_actions)


@router.post("/verify-video", response_model=VerifyVideoResponse)
async def verify_video(
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    face_video: Annotated[UploadFile, File(...)],
    national_card_image: Annotated[UploadFile, File(...)],
    challenge_token: OptionalTextForm = None,
) -> VerifyVideoResponse:
    video_bytes = await read_upload_bounded(face_video, settings.max_video_bytes, "face_video")
    card_bytes = await read_upload_bounded(
        national_card_image, settings.max_image_bytes, "national_card_image"
    )
    return await run_in_threadpool(
        service.verify_video,
        video_bytes=video_bytes,
        request_id=request_id,
        card_bytes=card_bytes,
        challenge_token=challenge_token,
    )


@router.post("/verify", response_model=CompleteVerificationResponse)
async def verify_complete_identity(
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    national_card_image: Annotated[UploadFile, File(...)],
    face_image: Annotated[UploadFile, File(...)],
    national_id: Annotated[str, Form(...)],
    first_name: Annotated[str, Form(...)],
    last_name: Annotated[str, Form(...)],
    father_name: Annotated[str, Form(...)],
    birth_date: Annotated[str, Form(...)],
    face_video: Annotated[
        UploadFile | None,
        File(
            description="MP4/MOV/WebM video (required when LIVENESS_ENABLED=true; optional when disabled)."
        ),
    ] = None,
    card_type: OptionalCardTypeForm = None,
    challenge_token: OptionalTextForm = None,
) -> CompleteVerificationResponse:
    if face_video is None and settings.liveness_enabled:
        raise RequestValidationError(
            [
                {
                    "type": "missing",
                    "loc": ("body", "face_video"),
                    "msg": "Field required",
                    "input": None,
                }
            ]
        )
    card_bytes = await read_upload_bounded(
        national_card_image, settings.max_image_bytes, "national_card_image"
    )
    face_bytes = await read_upload_bounded(face_image, settings.max_image_bytes, "face_image")
    video_bytes = (
        await read_upload_bounded(face_video, settings.max_video_bytes, "face_video")
        if face_video is not None
        else None
    )
    ocr_data = OcrDataInput(
        national_id=national_id,
        first_name=first_name,
        last_name=last_name,
        father_name=father_name,
        birth_date=birth_date,
        card_type=card_type,
    )
    return await run_in_threadpool(
        service.verify_complete,
        card_bytes=card_bytes,
        face_bytes=face_bytes,
        video_bytes=video_bytes,
        request_id=request_id,
        ocr_data=ocr_data,
        challenge_token=challenge_token,
    )
