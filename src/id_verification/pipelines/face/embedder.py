"""Commercial-safe ONNX face embedding generator (AuraFace-v1 Apache-2.0)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class AuraFaceEmbedder:
    """512-d L2-normalized face embedding extractor using fal/AuraFace-v1 (Apache-2.0)."""

    def __init__(self, model_path: Path, providers: list[str] | None = None) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"AuraFace model not found at {model_path}. Run scripts/download_models.py first."
            )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        available = ort.get_available_providers()
        chosen = [p for p in (providers or ["CPUExecutionProvider"]) if p in available]
        if not chosen:
            chosen = ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=chosen,
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def _forward_112(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_bgr_112,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        raw = self._session.run([self._output_name], {self._input_name: blob})[0][0]
        vec = np.asarray(raw, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed_aligned(self, aligned_bgr_112: np.ndarray, flip_tta: bool = True) -> np.ndarray:
        """Compute L2-normalized 512-d embedding from a 112x112 aligned BGR face crop."""
        if aligned_bgr_112.shape[:2] != (112, 112):
            aligned_bgr_112 = cv2.resize(aligned_bgr_112, (112, 112), interpolation=cv2.INTER_CUBIC)

        vec = self._forward_112(aligned_bgr_112)
        if flip_tta:
            vec_flip = self._forward_112(cv2.flip(aligned_bgr_112, 1))
            vec = vec + vec_flip
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
        return vec


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity clamped to [0.0, 1.0] for score reporting."""
    raw = float(np.dot(vec_a, vec_b))
    # Map cosine [-1, 1] -> keep standard positive similarity [0, 1] for reporting
    return max(0.0, min(1.0, raw))

