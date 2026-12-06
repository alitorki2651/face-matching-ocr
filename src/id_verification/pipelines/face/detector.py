"""Commercial-safe YuNet face detector and 5-point similarity-transform aligner."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from id_verification.core.runtime import enforce_cpu_runtime

# Standard 112x112 ArcFace / AuraFace-v1 alignment reference points
ARCFACE_REF_POINTS = np.array(
    [
        [38.2946, 51.6963],  # left eye (viewer's left)
        [73.5318, 51.5014],  # right eye (viewer's right)
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner (viewer's left)
        [70.7299, 92.2041],  # right mouth corner (viewer's right)
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    x: int
    y: int
    width: int
    height: int
    score: float
    landmarks_5pt: np.ndarray  # shape (5, 2) float32 in viewer-left-to-right order

    @property
    def bbox_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


class YuNetFaceDetector:
    """Thread-safe OpenCV YuNet face detector (MIT licensed)."""

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.65,
        nms_threshold: float = 0.3,
        top_k: int = 20,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found at {model_path}. Run scripts/download_models.py first."
            )
        enforce_cpu_runtime()
        self._model_path = str(model_path)
        self._score_threshold = score_threshold
        self._nms_threshold = nms_threshold
        self._top_k = top_k
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN_create(
            self._model_path,
            "",
            (320, 320),
            self._score_threshold,
            self._nms_threshold,
            self._top_k,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    def detect(self, image_bgr: np.ndarray, score_threshold: float | None = None) -> list[DetectedFace]:
        """Detect faces sorted descending by confidence * area."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        # Downscale huge mobile images for detection stability while tracking scale factor
        max_dim = 1280
        scale = 1.0
        proc = image_bgr
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            proc = cv2.resize(
                image_bgr,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        ph, pw = proc.shape[:2]
        with self._lock:
            if score_threshold is not None:
                self._detector.setScoreThreshold(score_threshold)
            else:
                self._detector.setScoreThreshold(self._score_threshold)
            self._detector.setInputSize((pw, ph))
            _, raw_dets = self._detector.detect(proc)

        if raw_dets is None or len(raw_dets) == 0:
            return []

        inv = 1.0 / scale
        faces: list[DetectedFace] = []
        for row in raw_dets:
            x, y, bw, bh = row[:4] * inv
            pts = row[4:14].reshape(5, 2) * inv
            # Canonicalize eye & mouth left/right ordering by x coordinate for upright faces
            eyes = pts[:2]
            if eyes[0, 0] > eyes[1, 0]:
                eyes = eyes[[1, 0]]
            nose = pts[2:3]
            mouth = pts[3:5]
            if mouth[0, 0] > mouth[1, 0]:
                mouth = mouth[[1, 0]]
            ordered_pts = np.vstack([eyes, nose, mouth]).astype(np.float32)

            faces.append(
                DetectedFace(
                    x=int(round(x)),
                    y=int(round(y)),
                    width=int(round(bw)),
                    height=int(round(bh)),
                    score=float(row[14]),
                    landmarks_5pt=ordered_pts,
                )
            )

        faces.sort(key=lambda f: f.area * f.score, reverse=True)
        return faces


def align_face_112(image_bgr: np.ndarray, landmarks_5pt: np.ndarray) -> np.ndarray:
    """Warp face to canonical 112x112 ArcFace / AuraFace template using similarity transform."""
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks_5pt.astype(np.float32),
        ARCFACE_REF_POINTS,
        method=cv2.LMEDS,
    )
    if matrix is None:
        return cv2.resize(image_bgr, (112, 112), interpolation=cv2.INTER_CUBIC)
    return cv2.warpAffine(
        image_bgr,
        matrix,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

