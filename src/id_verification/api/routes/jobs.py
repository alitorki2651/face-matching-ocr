"""Async job polling endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from id_verification.api.dependencies import AuthenticatedClient, StoreDep
from id_verification.schemas.verification import JobStatusResponse

router = APIRouter(prefix="/api/v1/national-id", tags=["jobs"])


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_verification_job_status(
    job_id: str,
    _client: AuthenticatedClient,
    store: StoreDep,
) -> JobStatusResponse:
    payload = store.get_job(job_id)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "JOB_NOT_FOUND", "message": "Verification job not found or expired."},
        )
    return JobStatusResponse(**payload)

