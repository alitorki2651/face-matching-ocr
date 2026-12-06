"""FastAPI dependencies for authentication, rate limiting, and service access."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Header, Request

from id_verification.config import Settings
from id_verification.core.rate_limit import RateLimiter
from id_verification.core.security import verify_api_credentials
from id_verification.core.session_store import EphemeralStore
from id_verification.services.verification_service import VerificationService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_request_id(x_request_id: Annotated[str | None, Header()] = None) -> str:
    return x_request_id.strip() if x_request_id and x_request_id.strip() else uuid.uuid4().hex


def require_authenticated_client(
    request: Request,
    x_api_key: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    settings: Settings = request.app.state.settings
    rate_limiter: RateLimiter = request.app.state.rate_limiter
    client_id = verify_api_credentials(x_api_key, authorization, settings)
    rate_limiter.check(client_id)
    return client_id


def get_verification_service(request: Request) -> VerificationService:
    return request.app.state.verification_service


def get_ephemeral_store(request: Request) -> EphemeralStore:
    return request.app.state.ephemeral_store


AuthenticatedClient = Annotated[str, Depends(require_authenticated_client)]
RequestIdDep = Annotated[str, Depends(get_request_id)]
ServiceDep = Annotated[VerificationService, Depends(get_verification_service)]
StoreDep = Annotated[EphemeralStore, Depends(get_ephemeral_store)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]

