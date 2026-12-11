"""Pydantic response schemas for video face verification & liveness detection."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from id_verification.schemas.common import ChallengeAction, ErrorDetail, VideoVerificationStatus


class ChallengeResponse(BaseModel):
    challenge_token: str
    challenges: list[ChallengeAction]
    challenges_fa: list[str]
    expires_at: datetime
    instructions_en: list[str]
    instructions_fa: list[str]


class SpoofSignals(BaseModel):
    static_frame_detected: bool = False
    passive_spoof_detected: bool = False
    screen_replay_suspected: bool = False
    planar_2d_motion_suspected: bool = False
    tracking_consistent: bool = True
    multiple_faces_detected: bool = False
    temporal_motion_score: float = Field(default=0.0, ge=0.0)
    passive_liveness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    tracking_consistency_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class VideoQualityMetrics(BaseModel):
    duration_seconds: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    sampled_frames: int = 0
    valid_face_frames: int = 0
    mean_blur_laplacian_var: float = 0.0


class VerifyVideoResponse(BaseModel):
    request_id: str
    verified: bool
    match_score: float = Field(default=0.0, ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    liveness_enabled: bool = True
    liveness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    liveness_passed: bool = False
    challenge_verified: bool | None = None
    spoof_signals: SpoofSignals = Field(default_factory=SpoofSignals)
    video_quality: VideoQualityMetrics = Field(default_factory=VideoQualityMetrics)
    status: VideoVerificationStatus
    errors: list[ErrorDetail] = Field(default_factory=list)

