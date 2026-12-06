"""FastAPI application entrypoint, security middleware, and lifecycle management."""

from __future__ import annotations

import asyncio
import copy
import uuid
from contextlib import asynccontextmanager
from typing import Any

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from redis import Redis

from id_verification.api.routes.health import router as health_router
from id_verification.api.routes.jobs import router as jobs_router
from id_verification.api.routes.national_id import router as national_id_router
from id_verification.config import Settings, get_settings
from id_verification.core.exceptions import VerificationError
from id_verification.core.logging import configure_logging, get_logger
from id_verification.core.rate_limit import RateLimiter
from id_verification.core.security import (
    ChallengeTokenManager,
    SecretCrypto,
    create_debug_bearer_token,
)
from id_verification.core.session_store import EphemeralStore
from id_verification.core.storage import TempStorageManager
from id_verification.services.verification_service import ServiceContainer, VerificationService

logger = get_logger(__name__)


async def _periodic_temp_cleanup(storage: TempStorageManager, interval_sec: int = 60) -> None:
    while True:
        await asyncio.sleep(interval_sec)
        removed = storage.cleanup_expired()
        if removed > 0:
            logger.info("temp_cleanup_swept", removed_files=removed)


def _inject_debug_header_defaults(schema: dict[str, Any], cfg: Settings) -> None:
    """Populate Swagger UI header defaults for local debug sessions."""
    debug_headers: dict[str, str] = {
        "authorization": f"Bearer {create_debug_bearer_token(cfg)}",
        "x-request-id": f"debug-{uuid.uuid4().hex[:12]}",
    }
    if cfg.default_api_key:
        debug_headers["x-api-key"] = cfg.default_api_key

    for path_item in schema.get("paths", {}).values():
        if not isinstance(path_item, dict):
            continue
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            for param in operation.get("parameters", []):
                if not isinstance(param, dict) or param.get("in") != "header":
                    continue
                header_name = str(param.get("name", "")).lower()
                if header_name not in debug_headers:
                    continue
                default_val = debug_headers[header_name]
                existing_schema = param.get("schema") if isinstance(param.get("schema"), dict) else {}
                title = existing_schema.get("title", param.get("name", header_name))
                # Use a concrete string schema so Swagger UI pre-fills the input box on Try it out.
                param["schema"] = {
                    "type": "string",
                    "title": title,
                    "default": default_val,
                }
                param["example"] = default_val


def create_app(
    settings: Settings | None = None,
    service_override: VerificationService | None = None,
    store_override: EphemeralStore | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    if cfg.debug and cfg.app_env == "production":
        logger.warning("debug_mode_ignored_in_production")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        redis_client: Redis | None = None
        arq_pool: Any = None
        if cfg.redis_url:
            redis_client = Redis.from_url(cfg.redis_url, decode_responses=False)
            try:
                arq_pool = await create_pool(RedisSettings.from_dsn(cfg.redis_url))
            except Exception as exc:
                logger.warning("arq_pool_init_failed", error=str(exc))

        crypto = SecretCrypto(cfg.encryption_key, app_env=cfg.app_env)
        storage = TempStorageManager(cfg.temp_dir, ttl_seconds=cfg.temp_file_ttl_seconds)
        store = store_override or EphemeralStore(
            crypto=crypto,
            session_ttl_seconds=cfg.session_ttl_seconds,
            job_ttl_seconds=cfg.job_ttl_seconds,
            redis_client=redis_client,
        )
        challenge_mgr = ChallengeTokenManager(
            signing_key=cfg.challenge_signing_key,
            ttl_seconds=cfg.challenge_ttl_seconds,
        )
        rate_limiter = RateLimiter(
            max_requests=cfg.rate_limit_requests,
            window_seconds=cfg.rate_limit_window_seconds,
            redis_client=redis_client,
        )

        if service_override is not None:
            verification_service = service_override
        else:
            container = ServiceContainer.build(
                settings=cfg,
                store=store,
                storage=storage,
                challenge_manager=challenge_mgr,
            )
            verification_service = VerificationService(container)

        app.state.settings = cfg
        app.state.redis_client = redis_client
        app.state.arq_pool = arq_pool
        app.state.ephemeral_store = store
        app.state.rate_limiter = rate_limiter
        app.state.verification_service = verification_service

        cleanup_task = asyncio.create_task(_periodic_temp_cleanup(storage))
        try:
            yield
        finally:
            cleanup_task.cancel()
            storage.cleanup_expired()
            if arq_pool is not None:
                await arq_pool.close()
            if redis_client is not None:
                redis_client.close()

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        debug=cfg.is_debug_mode,
        docs_url="/docs" if cfg.app_env != "production" else None,
        redoc_url="/redoc" if cfg.app_env != "production" else None,
        swagger_ui_parameters={"tryItOutEnabled": True} if cfg.is_debug_mode else None,
        lifespan=lifespan,
    )

    if cfg.parsed_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.parsed_cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "X-API-Key", "X-Request-ID"],
        )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        return response

    @app.exception_handler(VerificationError)
    async def verification_error_handler(_request: Request, exc: VerificationError) -> JSONResponse:
        headers = {}
        if exc.details and "retry_after_seconds" in exc.details:
            headers["Retry-After"] = str(exc.details["retry_after_seconds"])
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message, "field": exc.field},
            headers=headers,
        )

    app.include_router(health_router)
    app.include_router(national_id_router)
    app.include_router(jobs_router)

    if cfg.is_debug_mode:

        def custom_openapi() -> dict[str, Any]:
            if app.openapi_schema is None:
                app.openapi_schema = get_openapi(
                    title=app.title,
                    version=app.version,
                    openapi_version=app.openapi_version,
                    description=app.description,
                    routes=app.routes,
                )
            schema = copy.deepcopy(app.openapi_schema)
            _inject_debug_header_defaults(schema, cfg)
            return schema

        app.openapi = custom_openapi  # type: ignore[method-assign]

    return app


app = create_app()

