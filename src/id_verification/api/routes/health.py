"""Health and readiness probe routes."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def liveness_probe() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/ready")
async def readiness_probe(request: Request) -> JSONResponse:
    ready = getattr(request.app.state, "verification_service", None) is not None
    redis_client = getattr(request.app.state, "redis_client", None)
    redis_ok = True
    if redis_client is not None:
        try:
            redis_ok = bool(redis_client.ping())
        except Exception:
            redis_ok = False

    if ready and redis_ok:
        return JSONResponse(status_code=status.HTTP_200_OK, content={"status": "ready"})
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"status": "not_ready", "models_loaded": ready, "redis_ok": redis_ok},
    )

