"""National ID OCR, face verification, liveness challenge, and video verification routes."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Form, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from id_verification.api.dependencies import (
    AuthenticatedClient,
    RequestIdDep,
    ServiceDep,
    SettingsDep,
)
from id_verification.core.exceptions import VerificationError
from id_verification.core.storage import read_upload_bounded
from id_verification.schemas.common import ErrorDetail
from id_verification.schemas.face import VerifyFaceResponse
from id_verification.schemas.ocr import ExtractResponse
from id_verification.schemas.verification import (
    AsyncJobAcceptedResponse,
    CompleteVerificationResponse,
)
from id_verification.schemas.video import ChallengeResponse, VerifyVideoResponse

router = APIRouter(prefix="/api/v1/national-id", tags=["national-id"])


@router.post("/extract", response_model=ExtractResponse)
async def extract_national_id(
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    national_card_image: Annotated[UploadFile, File(...)],
    create_session: Annotated[bool, Form()] = False,
) -> ExtractResponse:
    card_bytes = await read_upload_bounded(
        national_card_image, settings.max_image_bytes, "national_card_image"
    )
    return await run_in_threadpool(
        service.extract_national_id,
        card_bytes=card_bytes,
        request_id=request_id,
        create_session=create_session,
    )


@router.post("/verify-face", response_model=VerifyFaceResponse)
async def verify_face(
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    face_image: Annotated[UploadFile, File(...)],
    national_card_image: Annotated[UploadFile | None, File()] = None,
    session_id: Annotated[str | None, Form()] = None,
) -> VerifyFaceResponse:
    if national_card_image is None and not session_id:
        raise VerificationError(
            code="CARD_OR_SESSION_REQUIRED",
            message="Provide either 'national_card_image' or a valid 'session_id'.",
            status_code=400,
        )

    face_bytes = await read_upload_bounded(face_image, settings.max_image_bytes, "face_image")
    card_bytes = (
        await read_upload_bounded(national_card_image, settings.max_image_bytes, "national_card_image")
        if national_card_image is not None
        else None
    )
    return await run_in_threadpool(
        service.verify_face,
        face_bytes=face_bytes,
        request_id=request_id,
        card_bytes=card_bytes,
        session_id=session_id,
    )


@router.post("/liveness/challenge", response_model=ChallengeResponse)
async def create_liveness_challenge(
    _client: AuthenticatedClient,
    service: ServiceDep,
    num_actions: Annotated[int, Query(ge=1, le=4)] = 2,
) -> ChallengeResponse:
    return service.issue_liveness_challenge(num_actions=num_actions)


@router.post(
    "/verify-video",
    response_model=VerifyVideoResponse | AsyncJobAcceptedResponse,
)
async def verify_video(
    request: Request,
    background_tasks: BackgroundTasks,
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    face_video: Annotated[UploadFile, File(...)],
    national_card_image: Annotated[UploadFile | None, File()] = None,
    session_id: Annotated[str | None, Form()] = None,
    challenge_token: Annotated[str | None, Form()] = None,
    async_mode: Annotated[bool, Query()] = False,
):
    if national_card_image is None and not session_id:
        raise VerificationError(
            code="CARD_OR_SESSION_REQUIRED",
            message="Provide either 'national_card_image' or a valid 'session_id'.",
            status_code=400,
        )

    video_bytes = await read_upload_bounded(face_video, settings.max_video_bytes, "face_video")
    card_bytes = (
        await read_upload_bounded(national_card_image, settings.max_image_bytes, "national_card_image")
        if national_card_image is not None
        else None
    )

    if async_mode or len(video_bytes) > settings.video_sync_max_bytes:
        job_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        service.save_job_pending(job_id)

        arq_pool = getattr(request.app.state, "arq_pool", None)
        if arq_pool is not None:
            await arq_pool.enqueue_job(
                "run_verify_video_job",
                job_id=job_id,
                request_id=request_id,
                video_bytes=video_bytes,
                card_bytes=card_bytes,
                session_id=session_id,
                challenge_token=challenge_token,
                created_at=created_at,
            )
        else:
            background_tasks.add_task(
                _run_video_background,
                service,
                job_id,
                request_id,
                video_bytes,
                card_bytes,
                session_id,
                challenge_token,
                created_at,
            )

        accepted = AsyncJobAcceptedResponse(
            request_id=request_id,
            job_id=job_id,
            status="PENDING",
            poll_url=f"/api/v1/national-id/jobs/{job_id}",
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=accepted.model_dump(mode="json"))

    return await run_in_threadpool(
        service.verify_video,
        video_bytes=video_bytes,
        request_id=request_id,
        card_bytes=card_bytes,
        session_id=session_id,
        challenge_token=challenge_token,
    )


@router.post(
    "/verify",
    response_model=CompleteVerificationResponse | AsyncJobAcceptedResponse,
)
async def verify_complete_identity(
    request: Request,
    background_tasks: BackgroundTasks,
    _client: AuthenticatedClient,
    request_id: RequestIdDep,
    service: ServiceDep,
    settings: SettingsDep,
    national_card_image: Annotated[UploadFile, File(...)],
    face_image: Annotated[UploadFile, File(...)],
    face_video: Annotated[UploadFile, File(...)],
    challenge_token: Annotated[str | None, Form()] = None,
    async_mode: Annotated[bool, Query()] = False,
):
    card_bytes = await read_upload_bounded(
        national_card_image, settings.max_image_bytes, "national_card_image"
    )
    face_bytes = await read_upload_bounded(face_image, settings.max_image_bytes, "face_image")
    video_bytes = await read_upload_bounded(face_video, settings.max_video_bytes, "face_video")

    if async_mode or len(video_bytes) > settings.video_sync_max_bytes:
        job_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        service.save_job_pending(job_id)

        arq_pool = getattr(request.app.state, "arq_pool", None)
        if arq_pool is not None:
            await arq_pool.enqueue_job(
                "run_verify_complete_job",
                job_id=job_id,
                request_id=request_id,
                card_bytes=card_bytes,
                face_bytes=face_bytes,
                video_bytes=video_bytes,
                challenge_token=challenge_token,
                created_at=created_at,
            )
        else:
            background_tasks.add_task(
                _run_complete_background,
                service,
                job_id,
                request_id,
                card_bytes,
                face_bytes,
                video_bytes,
                challenge_token,
                created_at,
            )

        accepted = AsyncJobAcceptedResponse(
            request_id=request_id,
            job_id=job_id,
            status="PENDING",
            poll_url=f"/api/v1/national-id/jobs/{job_id}",
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=accepted.model_dump(mode="json"))

    return await run_in_threadpool(
        service.verify_complete,
        card_bytes=card_bytes,
        face_bytes=face_bytes,
        video_bytes=video_bytes,
        request_id=request_id,
        challenge_token=challenge_token,
    )


def _run_video_background(
    service: ServiceDep,
    job_id: str,
    request_id: str,
    video_bytes: bytes,
    card_bytes: bytes | None,
    session_id: str | None,
    challenge_token: str | None,
    created_at: str,
) -> None:
    try:
        res = service.verify_video(
            video_bytes=video_bytes,
            request_id=request_id,
            card_bytes=card_bytes,
            session_id=session_id,
            challenge_token=challenge_token,
        )
        service.save_job_completed(job_id, res, created_at=created_at)
    except VerificationError as exc:
        service.save_job_failed(
            job_id, ErrorDetail(code=exc.code, message=exc.message, field=exc.field), created_at=created_at
        )
    except Exception:
        service.save_job_failed(
            job_id,
            ErrorDetail(code="ASYNC_VIDEO_ERROR", message="Unexpected error processing verification video."),
            created_at=created_at,
        )


def _run_complete_background(
    service: ServiceDep,
    job_id: str,
    request_id: str,
    card_bytes: bytes,
    face_bytes: bytes,
    video_bytes: bytes,
    challenge_token: str | None,
    created_at: str,
) -> None:
    try:
        res = service.verify_complete(
            card_bytes=card_bytes,
            face_bytes=face_bytes,
            video_bytes=video_bytes,
            request_id=request_id,
            challenge_token=challenge_token,
        )
        service.save_job_completed(job_id, res, created_at=created_at)
    except VerificationError as exc:
        service.save_job_failed(
            job_id, ErrorDetail(code=exc.code, message=exc.message, field=exc.field), created_at=created_at
        )
    except Exception:
        service.save_job_failed(
            job_id,
            ErrorDetail(code="ASYNC_VERIFICATION_ERROR", message="Unexpected error running complete verification."),
            created_at=created_at,
        )

