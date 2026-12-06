"""CPU-only runtime enforcement helpers for all ML, vision, and worker processes."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnxruntime as ort

CPU_ONNX_PROVIDER = "CPUExecutionProvider"


def configure_cpu_env() -> None:
    """Mask GPU/accelerator devices in process environment variables."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"


def enforce_cpu_runtime() -> None:
    """Enforce CPU-only execution across environment variables and OpenCV."""
    configure_cpu_env()
    import cv2

    if hasattr(cv2, "ocl"):
        cv2.ocl.setUseOpenCL(False)


def resolve_cpu_onnx_providers(_providers: Sequence[str] | None = None) -> list[str]:
    """Return strictly CPUExecutionProvider regardless of caller or environment overrides."""
    return [CPU_ONNX_PROVIDER]


def create_cpu_onnx_session(
    model_path: Path,
    model_label: str,
    providers: Sequence[str] | None = None,
) -> ort.InferenceSession:
    """Load an ONNX model strictly on CPUExecutionProvider with full graph optimization."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_label} model not found at {model_path}. Run scripts/download_models.py first."
        )
    enforce_cpu_runtime()
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=resolve_cpu_onnx_providers(providers),
    )
