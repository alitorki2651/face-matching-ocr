"""ARQ background worker for distributed async video and KYC verification jobs."""

from __future__ import annotations

from typing import Any

from arq.connections import RedisSettings
from redis import Redis

from id_verification.config import get_settings
from id_verification.core.exceptions import VerificationError
from id_verification.core.logging import configure_logging
from id_verification.core.security import ChallengeTokenManager, SecretCrypto
from id_verification.core.session_store import EphemeralStore
from id_verification.core.storage import TempStorageManager
from id_verification.schemas.common import ErrorDetail
from id_verification.services.verification_service import ServiceContainer, VerificationService


async def startup(ctx: dict[str, Any]) -> None:
    cfg = get_settings()
    configure_logging(cfg.log_level)
    redis_client = Redis.from_url(cfg.redis_url, decode_responses=False) if cfg.redis_url else None
    crypto = SecretCrypto(cfg.encryption_key, app_env=cfg.app_env)
    storage = TempStorageManager(cfg.temp_dir, ttl_seconds=cfg.temp_file_ttl_seconds)
    store = EphemeralStore(
        crypto=crypto,
        session_ttl_seconds=cfg.session_ttl_seconds,
        job_ttl_seconds=cfg.job_ttl_seconds,
        redis_client=redis_client,
    )
    challenge_mgr = ChallengeTokenManager(cfg.challenge_signing_key, cfg.challenge_ttl_seconds)
    container = ServiceContainer.build(cfg, store, storage, challenge_mgr)
    ctx["service"] = VerificationService(container)
    ctx["redis_client"] = redis_client


async def shutdown(ctx: dict[str, Any]) -> None:
    redis_client = ctx.get("redis_client")
    if redis_client is not None:
        redis_client.close()


async def run_verify_video_job(
    ctx: dict[str, Any],
    *,
    job_id: str,
    request_id: str,
    video_bytes: bytes,
    card_bytes: bytes | None,
    session_id: str | None,
    challenge_token: str | None,
    created_at: str,
) -> None:
    service: VerificationService = ctx["service"]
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


async def run_verify_complete_job(
    ctx: dict[str, Any],
    *,
    job_id: str,
    request_id: str,
    card_bytes: bytes,
    face_bytes: bytes,
    video_bytes: bytes,
    challenge_token: str | None,
    created_at: str,
) -> None:
    service: VerificationService = ctx["service"]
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


class WorkerSettings:
    functions = [run_verify_video_job, run_verify_complete_job]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url or "redis://localhost:6379/0")

