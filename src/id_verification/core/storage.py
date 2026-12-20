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
            raise InvalidFileError.from_template(
                "FILE_TOO_LARGE_UPLOAD",
                status_code=413,
                field_name=field_name,
                max_mb=max_bytes // (1024 * 1024),
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise InvalidFileError.from_template(
            "EMPTY_FILE",
            status_code=400,
            field_name=field_name,
        )
    return data


def decode_and_validate_image(
    raw_bytes: bytes,
    settings: Settings,
    field_name: str = "image",
) -> np.ndarray:
    """Validate image magic bytes, guard against pixel bombs, strip metadata, return BGR ndarray."""
    if len(raw_bytes) > settings.max_image_bytes:
        raise InvalidFileError.from_template(
            "FILE_TOO_LARGE_IMAGE",
            status_code=413,
            field_name=field_name,
        )

    mime = _detect_mime(raw_bytes[:512])
    if mime not in _ALLOWED_IMAGE_MIMES:
        raise InvalidFileError.from_template(
            "UNSUPPORTED_IMAGE_FORMAT",
            status_code=415,
            field_name=field_name,
            mime_en=mime or "unknown",
            mime_fa=mime or "نامشخص",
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
        raise InvalidFileError.from_template(
            "IMAGE_RESOLUTION_TOO_LARGE",
            status_code=400,
            field_name=field_name,
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidFileError.from_template(
            "MALFORMED_IMAGE",
            status_code=400,
            field_name=field_name,
        ) from exc

    if rgb.ndim != 3 or rgb.shape[0] < 64 or rgb.shape[1] < 64:
        raise InvalidFileError.from_template(
            "IMAGE_TOO_SMALL",
            status_code=400,
            field_name=field_name,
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
            raise InvalidFileError.from_template(
                "FILE_TOO_LARGE_VIDEO",
                status_code=413,
                max_mb=settings.max_video_bytes // (1024 * 1024),
            )

        mime = _detect_mime(raw_bytes[:4096])
        if mime not in _ALLOWED_VIDEO_MIMES:
            raise InvalidFileError.from_template(
                "UNSUPPORTED_VIDEO_FORMAT",
                status_code=415,
                mime_en=mime or "unknown",
                mime_fa=mime or "نامشخص",
            )

        ext = _MIME_TO_EXT.get(mime, ".mp4")
        temp_path = self._base_dir / f"{uuid.uuid4().hex}{ext}"
        try:
            fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as tmp_file:
                tmp_file.write(raw_bytes)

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
            raise InvalidFileError.from_template("MALFORMED_VIDEO_CONTAINER", status_code=400)
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            raw_frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            ok, first_frame = cap.read()

            if not ok or first_frame is None or width < 160 or height < 160:
                raise InvalidFileError.from_template("MALFORMED_VIDEO_STREAM", status_code=400)

            valid_fps = 1.0 <= fps <= 240.0
            valid_frame_count = 0 < raw_frame_count < 100_000
            if valid_fps and valid_frame_count:
                frame_count = int(raw_frame_count)
                duration = frame_count / fps
            else:
                # Streaming WebM recordings (e.g. browser MediaRecorder) often omit
                # duration metadata, causing OpenCV to report negative/zero frame counts
                # or timebase FPS (e.g. 1000). Probe sequentially via grab() instead.
                frame_count = 1
                last_pts_ms = max(0.0, float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0))
                max_probe_frames = int((fps if valid_fps else 60.0) * settings.max_video_duration_seconds) + 60
                max_ms = settings.max_video_duration_seconds * 1000.0
                while cap.grab():
                    frame_count += 1
                    pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    if pts_ms > last_pts_ms:
                        last_pts_ms = pts_ms
                    if last_pts_ms > max_ms:
                        raise InvalidFileError.from_template(
                            "VIDEO_TOO_LONG",
                            status_code=400,
                            duration=last_pts_ms / 1000.0,
                            max_seconds=settings.max_video_duration_seconds,
                        )
                    if frame_count > max_probe_frames:
                        est_duration = (
                            last_pts_ms / 1000.0
                            if last_pts_ms > 0.0
                            else (frame_count / fps if valid_fps else 0.0)
                        )
                        if est_duration > settings.max_video_duration_seconds:
                            raise InvalidFileError.from_template(
                                "VIDEO_TOO_LONG",
                                status_code=400,
                                duration=est_duration,
                                max_seconds=settings.max_video_duration_seconds,
                            )
                        raise InvalidFileError.from_template("MALFORMED_VIDEO_STREAM", status_code=400)

                if last_pts_ms > 0.0 and frame_count > 1:
                    duration = (last_pts_ms / 1000.0) * (frame_count / (frame_count - 1))
                    if not valid_fps and duration > 0.0:
                        fps = frame_count / duration
                elif valid_fps:
                    duration = frame_count / fps
                else:
                    raise InvalidFileError.from_template("MALFORMED_VIDEO_STREAM", status_code=400)
        finally:
            cap.release()

        if fps <= 0 or frame_count <= 0:
            raise InvalidFileError.from_template("MALFORMED_VIDEO_STREAM", status_code=400)
        if duration < settings.min_video_duration_seconds:
            raise InvalidFileError.from_template(
                "VIDEO_TOO_SHORT",
                status_code=400,
                duration=duration,
                min_seconds=settings.min_video_duration_seconds,
            )
        if duration > settings.max_video_duration_seconds:
            raise InvalidFileError.from_template(
                "VIDEO_TOO_LONG",
                status_code=400,
                duration=duration,
                max_seconds=settings.max_video_duration_seconds,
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
