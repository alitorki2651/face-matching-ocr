"""Multi-frame face tracking and identity consistency validation across video frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from id_verification.pipelines.face.detector import DetectedFace


@dataclass
class FaceTrackingSummary:
    tracked_frames: int
    total_frames: int
    consistency_ratio: float
    multiple_faces_detected: bool
    embedding_consistent: bool
    mean_pairwise_similarity: float


def _bbox_iou(a: DetectedFace, b: DetectedFace) -> float:
    ax1, ay1, ax2, ay2 = a.bbox_xyxy
    bx1, by1, bx2, by2 = b.bbox_xyxy
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    union = max(1, a.area + b.area - inter)
    return float(inter) / float(union)


def track_primary_face_across_frames(
    per_frame_detections: list[list[DetectedFace]],
    min_iou: float = 0.25,
) -> tuple[list[DetectedFace | None], FaceTrackingSummary]:
    """
    Track the primary subject face sequentially across sampled video frames and flag
    multi-face intrusions or discontinuous tracking jumps.
    """
    total = len(per_frame_detections)
    if total == 0:
        return [], FaceTrackingSummary(0, 0, 0.0, False, False, 0.0)

    multiple_faces = any(len(dets) > 1 for dets in per_frame_detections)
    tracked: list[DetectedFace | None] = []
    prev_face: DetectedFace | None = None
    continuous_hits = 0

    for dets in per_frame_detections:
        if not dets:
            tracked.append(None)
            continue

        if prev_face is None:
            chosen = dets[0]
            tracked.append(chosen)
            prev_face = chosen
            continuous_hits += 1
            continue

        # Select detection with best IoU / centroid continuity to previously tracked face
        best_det = max(dets, key=lambda d: _bbox_iou(prev_face, d))
        iou = _bbox_iou(prev_face, best_det)
        if iou >= min_iou:
            tracked.append(best_det)
            prev_face = best_det
            continuous_hits += 1
        else:
            # Allow large head turns if single face remains near center
            pcx = prev_face.x + 0.5 * prev_face.width
            pcy = prev_face.y + 0.5 * prev_face.height
            dcx = best_det.x + 0.5 * best_det.width
            dcy = best_det.y + 0.5 * best_det.height
            shift = np.hypot(dcx - pcx, dcy - pcy) / max(1.0, float(prev_face.width))
            if shift <= 0.85:
                tracked.append(best_det)
                prev_face = best_det
                continuous_hits += 1
            else:
                tracked.append(None)

    consistency_ratio = float(continuous_hits) / float(total)
    return tracked, FaceTrackingSummary(
        tracked_frames=continuous_hits,
        total_frames=total,
        consistency_ratio=round(consistency_ratio, 4),
        multiple_faces_detected=multiple_faces,
        embedding_consistent=True,
        mean_pairwise_similarity=1.0,
    )


def evaluate_embedding_consistency(
    frame_embeddings: list[np.ndarray],
    min_mean_similarity: float = 0.65,
) -> tuple[bool, float]:
    """Ensure the face identity stays consistent across all tracked video frames (catches face swaps)."""
    if len(frame_embeddings) < 2:
        return False, 0.0
    centroid = np.mean(np.vstack(frame_embeddings), axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0:
        centroid = centroid / norm
    sims = [float(np.dot(emb, centroid)) for emb in frame_embeddings]
    mean_sim = float(np.mean(sims))
    min_sim = float(np.min(sims))
    consistent = mean_sim >= min_mean_similarity and min_sim >= (min_mean_similarity - 0.15)
    return consistent, round(mean_sim, 4)

