"""Passive face anti-spoofing using MiniFASNetV2 and MiniFASNetV1SE ONNX models."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from id_verification.pipelines.face.detector import DetectedFace


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def _crop_with_scale(image_bgr: np.ndarray, face: DetectedFace, scale: float, out_size: int = 80) -> np.ndarray:
    """Crop context-expanded square-aligned region around face bbox matching MiniFASNet training."""
    img_h, img_w = image_bgr.shape[:2]
    src_w, src_h = float(face.width), float(face.height)
    cx = face.x + src_w * 0.5
    cy = face.y + src_h * 0.5

    max_scale = min((img_w - 1) / max(1.0, src_w), (img_h - 1) / max(1.0, src_h))
    eff_scale = min(scale, max(1.0, max_scale))
    box_w = src_w * eff_scale
    box_h = src_h * eff_scale

    x1 = int(round(cx - box_w * 0.5))
    y1 = int(round(cy - box_h * 0.5))
    x2 = int(round(cx + box_w * 0.5))
    y2 = int(round(cy + box_h * 0.5))

    # Pad borders safely if expanded context extends beyond frame edges
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - img_w)
    pad_bot = max(0, y2 - img_h)

    crop = image_bgr[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
    if pad_left or pad_top or pad_right or pad_bot:
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bot, pad_left, pad_right, cv2.BORDER_REFLECT_101
        )
    if crop.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


class PassiveAntiSpoofEnsemble:
    """Ensemble of MiniFASNetV2 (scale 2.7) and MiniFASNetV1SE (scale 4.0) ONNX models (Apache-2.0)."""

    def __init__(
        self,
        model_v2_path: Path,
        model_v1se_path: Path,
        providers: list[str] | None = None,
    ) -> None:
        available = ort.get_available_providers()
        chosen = [p for p in (providers or ["CPUExecutionProvider"]) if p in available] or [
            "CPUExecutionProvider"
        ]
        self._models: list[tuple[ort.InferenceSession, str, str, float]] = []
        for path, scale in ((model_v2_path, 2.7), (model_v1se_path, 4.0)):
            if not path.exists():
                raise FileNotFoundError(
                    f"Passive anti-spoof model not found at {path}. Run scripts/download_models.py first."
                )
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(path), sess_options=opts, providers=chosen)
            self._models.append(
                (sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name, scale)
            )

    def predict_frame_liveness(self, frame_bgr: np.ndarray, face: DetectedFace) -> float:
        """Return ensemble probability [0.0, 1.0] that the face frame is live/real (class index 1)."""
        probs_sum = 0.0
        for sess, in_name, out_name, scale in self._models:
            crop = _crop_with_scale(frame_bgr, face, scale=scale, out_size=80)
            tensor = crop.astype(np.float32)
            tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]  # NCHW BGR [0..255]
            logits = sess.run([out_name], {in_name: tensor})[0]
            probs = _softmax(np.asarray(logits, dtype=np.float32))
            # Class index 1 corresponds to real/live face in Silent-Face-Anti-Spoofing
            probs_sum += float(probs[0, 1])
        return probs_sum / float(len(self._models))

