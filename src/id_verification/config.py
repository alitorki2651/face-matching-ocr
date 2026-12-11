"""Application configuration loaded from environment variables."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from id_verification.core.runtime import CPU_ONNX_PROVIDER


class Settings(BaseSettings):
    """Typed service configuration with secure defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    app_name: str = "Iranian National ID Verification Service"
    log_level: str = "INFO"

    # Security & Authentication
    api_keys: str = Field(default="dev-local-api-key-change-me")
    jwt_secret_key: str = Field(default="")
    jwt_algorithm: str = "HS256"
    challenge_signing_key: str = Field(default="dev-challenge-secret-change-me")
    challenge_ttl_seconds: int = 120
    cors_allowed_origins: str = Field(default="")

    # Rate Limiting
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60

    # Ephemeral Storage & Retention
    temp_dir: Path = Field(default=Path("./.runtime_tmp"))
    temp_file_ttl_seconds: int = 300

    # Model Artifacts & Runtime
    model_dir: Path = Field(default=Path("./models"))
    easyocr_model_dir: str = Field(default="")
    onnx_providers: str = Field(default="CPUExecutionProvider")
    enable_gpu: bool = False
    ocr_use_tesseract_crosscheck: bool = True

    # Input Limits
    max_image_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_video_bytes: int = 30 * 1024 * 1024
    min_video_duration_seconds: float = 1.5
    max_video_duration_seconds: float = 15.0
    video_sample_frames: int = 24

    # Calibrated Domain Thresholds (kept strictly separate)
    ocr_min_field_confidence: float = 0.40
    face_verify_threshold: float = 0.36
    face_review_threshold: float = 0.28
    face_min_size_px: int = 64
    face_min_laplacian_var: float = 35.0
    card_portrait_min_size_px: int = 42
    liveness_enabled: bool = True
    liveness_passive_threshold: float = 0.55
    liveness_min_temporal_motion: float = 0.0025
    liveness_require_active_challenge: bool = False
    liveness_active_mirrored_video: bool = False
    video_min_track_consistency: float = 0.75

    @field_validator("temp_dir", "model_dir", mode="before")
    @classmethod
    def _coerce_path(cls, value: str | Path) -> Path:
        return Path(value)

    @field_validator("enable_gpu", mode="before")
    @classmethod
    def _force_cpu_only(cls, _value: Any) -> bool:
        """Force CPU-only execution across all processes and pipelines."""
        return False

    @field_validator("onnx_providers", mode="before")
    @classmethod
    def _force_cpu_onnx_providers(cls, _value: Any) -> str:
        """Force ONNX Runtime execution providers strictly to CPU."""
        return CPU_ONNX_PROVIDER

    @property
    def is_debug_mode(self) -> bool:
        """Return True only when debug is enabled outside production."""
        return bool(self.debug and self.app_env != "production")

    @property
    def ordered_api_keys(self) -> list[str]:
        return [item.strip() for item in self.api_keys.split(",") if item.strip()]

    @property
    def parsed_api_keys(self) -> set[str]:
        return set(self.ordered_api_keys)

    @property
    def default_api_key(self) -> str | None:
        keys = self.ordered_api_keys
        return keys[0] if keys else None

    @property
    def effective_jwt_secret_key(self) -> str:
        """Return configured JWT secret, or a deterministic dev secret in debug mode."""
        if self.jwt_secret_key:
            return self.jwt_secret_key
        if self.is_debug_mode:
            return hashlib.sha256(f"debug-jwt:{self.challenge_signing_key}".encode()).hexdigest()
        return ""

    @property
    def parsed_onnx_providers(self) -> list[str]:
        return [CPU_ONNX_PROVIDER]

    @property
    def parsed_cors_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_allowed_origins.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()

