#!/usr/bin/env python3
"""Download and verify all offline AI model weights into the local models directory."""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from id_verification.core.runtime import configure_cpu_env  # noqa: E402

DIRECT_DOWNLOADS: dict[str, tuple[str, int]] = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        100_000,
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        10_000_000,
    ),
    "MiniFASNetV2.onnx": (
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx",
        500_000,
    ),
    "MiniFASNetV1SE.onnx": (
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV1SE.onnx",
        500_000,
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        1_000_000,
    ),
}


def download_file(url: str, dest: Path, min_bytes: int) -> None:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[ok] {dest.name} already present ({dest.stat().st_size:,} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {dest.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "id-verification-model-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
    size = tmp_path.stat().st_size
    if size < min_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {dest.name} is unexpectedly small ({size} bytes).")
    os.replace(tmp_path, dest)
    print(f"[done] {dest.name} ({size:,} bytes)")


def fetch_auraface(model_dir: Path) -> None:
    """Fetch ONLY Apache-2.0 AuraFace-v1 embedding weights (glintr100.onnx + LICENSE.md)."""
    target_dir = model_dir / "auraface"
    target_dir.mkdir(parents=True, exist_ok=True)
    glint_path = target_dir / "glintr100.onnx"
    if glint_path.exists() and glint_path.stat().st_size > 100_000_000:
        print(f"[ok] auraface/glintr100.onnx already present ({glint_path.stat().st_size:,} bytes)")
        return
    for filename in ("glintr100.onnx", "LICENSE.md"):
        print(f"[download] fal/AuraFace-v1/{filename}")
        hf_hub_download(
            repo_id="fal/AuraFace-v1",
            filename=filename,
            local_dir=str(target_dir),
        )


def warmup_easyocr(easyocr_dir: str | None) -> None:
    import easyocr

    kwargs: dict[str, object] = {"gpu": False, "download_enabled": True}
    if easyocr_dir:
        kwargs["model_storage_directory"] = easyocr_dir
    print("[warmup] Initializing EasyOCR (fa) models...")
    easyocr.Reader(["fa"], **kwargs)
    print("[done] EasyOCR (fa) models ready")


def main() -> None:
    configure_cpu_env()
    parser = argparse.ArgumentParser(description="Download offline model weights.")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--easyocr-dir", type=str, default=None)
    parser.add_argument("--skip-easyocr", action="store_true")
    args = parser.parse_args()

    args.model_dir.mkdir(parents=True, exist_ok=True)
    for filename, (url, min_bytes) in DIRECT_DOWNLOADS.items():
        download_file(url, args.model_dir / filename, min_bytes)

    fetch_auraface(args.model_dir)
    if not args.skip_easyocr:
        warmup_easyocr(args.easyocr_dir)


if __name__ == "__main__":
    main()

