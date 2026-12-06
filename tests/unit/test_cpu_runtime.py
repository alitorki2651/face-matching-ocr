"""Unit tests verifying CPU-only runtime enforcement across all pipelines and entrypoints."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import pytest
from mediapipe.tasks import python as mp_python
from scripts.run_api import build_launch_spec

from id_verification.config import Settings
from id_verification.core.runtime import (
    CPU_ONNX_PROVIDER,
    enforce_cpu_runtime,
    resolve_cpu_onnx_providers,
)
from id_verification.pipelines.card.ocr_engine import PersianOcrEngine
from id_verification.pipelines.face.detector import YuNetFaceDetector
from id_verification.pipelines.face.embedder import AuraFaceEmbedder
from id_verification.pipelines.liveness.active import MediaPipeActiveLivenessVerifier
from id_verification.pipelines.liveness.passive import PassiveAntiSpoofEnsemble


def test_settings_forces_cpu_even_when_gpu_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_GPU", "true")
    monkeypatch.setenv("ONNX_PROVIDERS", "CUDAExecutionProvider,TensorrtExecutionProvider")

    cfg = Settings(
        app_env="test",
        enable_gpu=True,
        onnx_providers="CUDAExecutionProvider",
    )
    assert cfg.enable_gpu is False
    assert cfg.onnx_providers == CPU_ONNX_PROVIDER
    assert cfg.parsed_onnx_providers == [CPU_ONNX_PROVIDER]


def test_enforce_cpu_runtime_masks_gpu_and_disables_opencl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("OPENCV_OPENCL_DEVICE", "GPU")

    enforce_cpu_runtime()

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["HIP_VISIBLE_DEVICES"] == ""
    assert os.environ["ROCR_VISIBLE_DEVICES"] == ""
    assert os.environ["OPENCV_OPENCL_DEVICE"] == "disabled"
    assert cv2.ocl.useOpenCL() is False


def test_resolve_cpu_onnx_providers_ignores_gpu_providers() -> None:
    assert resolve_cpu_onnx_providers(None) == [CPU_ONNX_PROVIDER]
    assert resolve_cpu_onnx_providers(["CUDAExecutionProvider", "AzureExecutionProvider"]) == [
        CPU_ONNX_PROVIDER
    ]


def test_runner_build_launch_spec_enforces_cpu_env() -> None:
    _, env = build_launch_spec(
        debug=False,
        base_env={
            "CUDA_VISIBLE_DEVICES": "0",
            "ENABLE_GPU": "true",
            "ONNX_PROVIDERS": "CUDAExecutionProvider",
        },
    )
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["HIP_VISIBLE_DEVICES"] == ""
    assert env["ROCR_VISIBLE_DEVICES"] == ""
    assert env["OPENCV_OPENCL_DEVICE"] == "disabled"
    assert env["ENABLE_GPU"] == "false"
    assert env["ONNX_PROVIDERS"] == CPU_ONNX_PROVIDER


def test_persian_ocr_engine_forces_cpu_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _FakeReader:
        device = "cpu"

    def _fake_reader(langs, **kwargs):
        captured["langs"] = langs
        captured["kwargs"] = kwargs
        return _FakeReader()

    monkeypatch.setattr("id_verification.pipelines.card.ocr_engine.easyocr.Reader", _fake_reader)

    engine = PersianOcrEngine(enable_gpu=True)
    assert captured["langs"] == ["fa"]
    assert captured["kwargs"]["gpu"] is False
    assert engine._reader.device == "cpu"


def test_yunet_detector_passes_explicit_cpu_backend_and_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_model = tmp_path / "yunet.onnx"
    fake_model.write_bytes(b"stub")
    captured_args: list[object] = []

    def _fake_create(*args):
        captured_args.extend(args)
        return object()

    monkeypatch.setattr(cv2, "FaceDetectorYN_create", _fake_create)

    YuNetFaceDetector(fake_model)
    assert captured_args[6] == cv2.dnn.DNN_BACKEND_OPENCV
    assert captured_args[7] == cv2.dnn.DNN_TARGET_CPU


def test_mediapipe_active_verifier_passes_cpu_delegate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_task = tmp_path / "face_landmarker.task"
    fake_task.write_bytes(b"stub")
    captured_base_opts: dict[str, object] = {}

    orig_base_options = mp_python.BaseOptions

    def _fake_base_options(*, model_asset_path: str, delegate=None):
        captured_base_opts["model_asset_path"] = model_asset_path
        captured_base_opts["delegate"] = delegate
        return orig_base_options(model_asset_path=model_asset_path, delegate=delegate)

    _fake_base_options.Delegate = orig_base_options.Delegate

    monkeypatch.setattr(
        "id_verification.pipelines.liveness.active.mp_python.BaseOptions",
        _fake_base_options,
    )
    monkeypatch.setattr(
        "id_verification.pipelines.liveness.active.mp_vision.FaceLandmarker.create_from_options",
        lambda _opts: type("_FakeLandmarker", (), {"close": lambda self: None})(),
    )

    verifier = MediaPipeActiveLivenessVerifier(fake_task)
    assert captured_base_opts["delegate"] == orig_base_options.Delegate.CPU
    verifier.close()


def test_real_models_bind_to_cpu_only(project_root: Path) -> None:
    model_dir = project_root / "models"
    glint_path = model_dir / "auraface" / "glintr100.onnx"
    v2_path = model_dir / "MiniFASNetV2.onnx"
    v1se_path = model_dir / "MiniFASNetV1SE.onnx"
    yunet_path = model_dir / "face_detection_yunet_2023mar.onnx"
    landmarker_path = model_dir / "face_landmarker.task"

    if not all(p.exists() for p in (glint_path, v2_path, v1se_path, yunet_path, landmarker_path)):
        pytest.skip("Offline models not downloaded in ./models.")

    embedder = AuraFaceEmbedder(glint_path, providers=["CUDAExecutionProvider", "AzureExecutionProvider"])
    assert embedder._session.get_providers() == [CPU_ONNX_PROVIDER]

    ensemble = PassiveAntiSpoofEnsemble(
        v2_path,
        v1se_path,
        providers=["CUDAExecutionProvider", "AzureExecutionProvider"],
    )
    assert all(sess.get_providers() == [CPU_ONNX_PROVIDER] for sess, _, _, _ in ensemble._models)

    detector = YuNetFaceDetector(yunet_path)
    assert detector._detector is not None

    active = MediaPipeActiveLivenessVerifier(landmarker_path)
    active.close()
