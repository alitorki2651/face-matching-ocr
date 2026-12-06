"""Secure file validation, sanitization, and auto-expiring temporary storage."""

from __future__ import annotations

import io
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import cv2
import filetype
import numpy as np
from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from id_verification.config import Settings
from id_verification.core.exceptions import InvalidFileError
from id_verification.core.logging import get_logger

logger = get_logger(__name__)

_ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png"}
_ALLOWED_VIDEO_MIMES = {"video/mp4", "video/quicktime", "video/webm", "video/x-matroska"}
_MIME_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}


@dataclass
class ValidatedVideoMetadata:
    mime_type: str
    size_bytes: int
    duration_seconds: float
    fps: float
    frame_count: int
    width: int
    height: int


def _detect_mime(header: bytes) -> str | None:
    """Detect real file MIME type from magic bytes only (never file extension)."""
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    kind = filetype.guess(header)
    return kind.mime if kind else None


async def read_upload_bounded(upload: UploadFile, max_bytes: int, field_name: str) -> bytes:
    """Read an uploaded stream in chunks while enforcing hard byte limits."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise InvalidFileError(
                code="FILE_TOO_LARGE",
                message=f"Uploaded '{field_name}' exceeds maximum size of {max_bytes // (1024 * 1024)} MB.",
                status_code=413,
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise InvalidFileError(
            code="EMPTY_FILE",
            message=f"Uploaded '{field_name}' is empty.",
            status_code=400,
        )
    return data


def decode_and_validate_image(
    raw_bytes: bytes,
    settings: Settings,
    field_name: str = "image",
) -> np.ndarray:
    """Validate image magic bytes, guard against pixel bombs, strip metadata, return BGR ndarray."""
    if len(raw_bytes) > settings.max_image_bytes:
        raise InvalidFileError(
            code="FILE_TOO_LARGE",
            message=f"Image '{field_name}' exceeds maximum allowed size.",
            status_code=413,
        )

    mime = _detect_mime(raw_bytes[:512])
    if mime not in _ALLOWED_IMAGE_MIMES:
        raise InvalidFileError(
            code="UNSUPPORTED_IMAGE_FORMAT",
            message=f"Image '{field_name}' must be a valid JPEG or PNG file (detected: {mime or 'unknown'}).",
            status_code=415,
        )

    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            rgb = np.asarray(img, dtype=np.uint8)
    except Image.DecompressionBombError as exc:
        raise InvalidFileError(
            code="IMAGE_RESOLUTION_TOO_LARGE",
            message=f"Image '{field_name}' exceeds maximum pixel count.",
            status_code=400,
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidFileError(
            code="MALFORMED_IMAGE",
            message=f"Image '{field_name}' is corrupted or cannot be decoded.",
            status_code=400,
        ) from exc

    if rgb.ndim != 3 or rgb.shape[0] < 64 or rgb.shape[1] < 64:
        raise InvalidFileError(
            code="IMAGE_TOO_SMALL",
            message=f"Image '{field_name}' resolution is too small for reliable analysis.",
            status_code=400,
        )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class TempStorageManager:
    """Secure temporary directory with restrictive permissions and immediate cleanup."""

    def __init__(self, base_dir: Path, ttl_seconds: int = 300) -> None:
        self._base_dir = base_dir
        self._ttl_seconds = ttl_seconds
        self._base_dir.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            os.chmod(self._base_dir, 0o700)

    @contextmanager
    def managed_video_file(self, raw_bytes: bytes, settings: Settings) -> Iterator[tuple[Path, ValidatedVideoMetadata]]:
        """Validate video magic bytes/container, write to isolated temp file, and securely delete afterwards."""
        if len(raw_bytes) > settings.max_video_bytes:
            raise InvalidFileError(
                code="FILE_TOO_LARGE",
                message=f"Video exceeds maximum allowed size of {settings.max_video_bytes // (1024 * 1024)} MB.",
                status_code=413,
            )

        mime = _detect_mime(raw_bytes[:4096])
        if mime not in _ALLOWED_VIDEO_MIMES:
            raise InvalidFileError(
                code="UNSUPPORTED_VIDEO_FORMAT",
                message=f"Video must be MP4, MOV, or WebM (detected: {mime or 'unknown'}).",
                status_code=415,
            )

        ext = _MIME_TO_EXT.get(mime, ".mp4")
        temp_path = self._base_dir / f"{uuid.uuid4().hex}{ext}"
        try:
            fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, raw_bytes)
            finally:
                os.close(fd)

            metadata = self._probe_video(temp_path, mime, len(raw_bytes), settings)
            yield temp_path, metadata
        finally:
            self._secure_unlink(temp_path)

    @staticmethod
    def _probe_video(
        video_path: Path, mime_type: str, size_bytes: int, settings: Settings
    ) -> ValidatedVideoMetadata:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise InvalidFileError(
                code="MALFORMED_VIDEO",
                message="Uploaded video container cannot be opened or decoded.",
                status_code=400,
            )
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            ok, first_frame = cap.read()
        finally:
            cap.release()

        if not ok or first_frame is None or width < 160 or height < 160 or fps <= 0 or frame_count <= 0:
            raise InvalidFileError(
                code="MALFORMED_VIDEO",
                message="Video has invalid streams, unsupported codec, or insufficient resolution.",
                status_code=400,
            )

        duration = frame_count / fps
        if duration < settings.min_video_duration_seconds:
            raise InvalidFileError(
                code="VIDEO_TOO_SHORT",
                message=f"Video duration ({duration:.1f}s) is below minimum {settings.min_video_duration_seconds:.1f}s.",
                status_code=400,
            )
        if duration > settings.max_video_duration_seconds:
            raise InvalidFileError(
                code="VIDEO_TOO_LONG",
                message=f"Video duration ({duration:.1f}s) exceeds maximum {settings.max_video_duration_seconds:.1f}s.",
                status_code=400,
            )

        return ValidatedVideoMetadata(
            mime_type=mime_type,
            size_bytes=size_bytes,
            duration_seconds=duration,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
        )

    @staticmethod
    def _secure_unlink(path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except OSError as exc:
            logger.warning("temp_file_delete_failed", error=str(exc))

    def cleanup_expired(self) -> int:
        """Delete orphaned temporary files older than configured TTL."""
        now = time.time()
        removed = 0
        for item in self._base_dir.iterdir():
            if not item.is_file():
                continue
            try:
                if now - item.stat().st_mtime > self._ttl_seconds:
                    item.unlink()
                    removed += 1
            except OSError:
                continue
        return removed
