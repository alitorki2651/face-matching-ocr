"""Card boundary localization and perspective rectification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CANONICAL_WIDTH = 1000
CANONICAL_HEIGHT = 630  # ISO/IEC 7810 ID-1 ratio (~1.587)


@dataclass
class CardLocalizationResult:
    warped_bgr: np.ndarray
    cropped_found: bool
    quad_points: np.ndarray | None  # shape (4, 2) in input coordinates


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _is_valid_card_quad(
    quad: np.ndarray,
    img_w: int,
    img_h: int,
    fill_ratio: float,
) -> bool:
    img_area = float(img_w * img_h)
    area = float(cv2.contourArea(quad))
    area_ratio = area / max(1.0, img_area)
    if area_ratio < 0.16 or area_ratio > 0.94:
        return False

    # Reject irregular blobs that do not look like a crisp rectangular ID card
    if fill_ratio < 0.80:
        return False

    ordered = _order_quad_points(quad)
    # Reject internal-region crops that hug two image edges (e.g. (0,0)) while stopping inside opposite edge
    min_x, min_y = float(np.min(ordered[:, 0])), float(np.min(ordered[:, 1]))
    max_x, max_y = float(np.max(ordered[:, 0])), float(np.max(ordered[:, 1]))
    touches_left = min_x < 0.02 * img_w
    touches_top = min_y < 0.02 * img_h
    touches_right = max_x > 0.98 * img_w
    touches_bottom = max_y > 0.98 * img_h
    edge_touches = int(touches_left) + int(touches_top) + int(touches_right) + int(touches_bottom)
    if edge_touches >= 2 and area_ratio < 0.86:
        return False

    w_top = float(np.linalg.norm(ordered[1] - ordered[0]))
    w_bot = float(np.linalg.norm(ordered[2] - ordered[3]))
    h_left = float(np.linalg.norm(ordered[3] - ordered[0]))
    h_right = float(np.linalg.norm(ordered[2] - ordered[1]))

    avg_w = 0.5 * (w_top + w_bot)
    avg_h = 0.5 * (h_left + h_right)
    if min(avg_w, avg_h) < 40:
        return False

    ratio = max(avg_w, avg_h) / min(avg_w, avg_h)
    if not (1.28 <= ratio <= 1.90):
        return False

    if min(w_top, w_bot) / max(w_top, w_bot) < 0.72:
        return False
    return min(h_left, h_right) / max(h_left, h_right) >= 0.72


def _extract_quad_candidates(small_bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Generate `(quad_4x2, rectangular_fill_ratio)` candidates across Canny, Lightness, and Lab b* maps."""
    candidates: list[tuple[np.ndarray, float]] = []
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    b_lab_inv = 255 - lab[:, :, 2]  # Cool pastel cards stand out strongly from warm wood/stone tables

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    binary_maps: list[np.ndarray] = []

    for channel in (gray, l_chan):
        blurred = cv2.GaussianBlur(channel, (5, 5), 0)
        median = float(np.median(blurred))
        lower = int(max(10, 0.5 * median))
        upper = int(min(240, max(80, 1.5 * median)))
        edges_canny = cv2.Canny(blurred, lower, upper)
        binary_maps.append(cv2.morphologyEx(edges_canny, cv2.MORPH_CLOSE, kernel, iterations=2))
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_maps.append(cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2))

    # Lab b* inverse Otsu (separates cool card from warm table/desk backgrounds cleanly)
    _, otsu_b = cv2.threshold(b_lab_inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_b = cv2.morphologyEx(otsu_b, cv2.MORPH_CLOSE, kernel, iterations=2)
    th_b = cv2.morphologyEx(th_b, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8), iterations=1)
    binary_maps.append(th_b)

    for bmap in binary_maps:
        contours, _ = cv2.findContours(bmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
        for cnt in contours:
            cnt_area = float(cv2.contourArea(cnt))
            if cnt_area <= 0:
                continue
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect).astype(np.float32)
            box_area = max(1.0, float(cv2.contourArea(box)))
            fill_ratio = cnt_area / box_area

            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            quad = box
            if peri > 0:
                for eps_factor in (0.02, 0.035, 0.05):
                    approx = cv2.approxPolyDP(hull, eps_factor * peri, True)
                    if len(approx) == 4:
                        quad = approx.reshape(4, 2).astype(np.float32)
                        break
            candidates.append((quad, fill_ratio))

    return candidates


def localize_and_dewarp_card(image_bgr: np.ndarray) -> CardLocalizationResult:
    """Detect card boundaries when surrounded by background and warp to canonical ID-1 size."""
    h, w = image_bgr.shape[:2]
    max_dim = 900
    scale = 1.0
    small = image_bgr
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        small = cv2.resize(
            image_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    sh, sw = small.shape[:2]
    img_area = float(sh * sw)
    candidates = _extract_quad_candidates(small)

    best_quad: np.ndarray | None = None
    best_score = -1.0
    for quad, fill_ratio in candidates:
        if not _is_valid_card_quad(quad, sw, sh, fill_ratio):
            continue
        area_ratio = float(cv2.contourArea(quad)) / img_area
        ordered = _order_quad_points(quad)
        w_est = float(np.linalg.norm(ordered[1] - ordered[0]))
        h_est = float(np.linalg.norm(ordered[3] - ordered[0]))
        ratio = max(w_est, h_est) / max(1.0, min(w_est, h_est))
        ratio_score = 1.0 - min(1.0, abs(ratio - 1.586) / 0.45)
        score = fill_ratio * 0.45 + ratio_score * 0.35 + min(1.0, area_ratio / 0.70) * 0.20
        if score > best_score:
            best_score = score
            best_quad = ordered

    if best_quad is not None:
        full_quad = best_quad / scale
        w_est = 0.5 * (
            np.linalg.norm(full_quad[1] - full_quad[0])
            + np.linalg.norm(full_quad[2] - full_quad[3])
        )
        h_est = 0.5 * (
            np.linalg.norm(full_quad[3] - full_quad[0])
            + np.linalg.norm(full_quad[2] - full_quad[1])
        )
        if w_est >= h_est:
            dst_w, dst_h = CANONICAL_WIDTH, CANONICAL_HEIGHT
        else:
            dst_w, dst_h = CANONICAL_HEIGHT, CANONICAL_WIDTH

        dst = np.array(
            [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(full_quad.astype(np.float32), dst)
        warped = cv2.warpPerspective(
            image_bgr,
            matrix,
            (dst_w, dst_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return CardLocalizationResult(warped_bgr=warped, cropped_found=True, quad_points=full_quad)

    # Already tightly cropped card fallback: normalize resolution while preserving full frame
    if w >= h:
        target_w = max(CANONICAL_WIDTH, min(1400, w))
        target_h = int(round(h * (target_w / float(w))))
    else:
        target_h = max(CANONICAL_WIDTH, min(1400, h))
        target_w = int(round(w * (target_h / float(h))))
    resized = cv2.resize(image_bgr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    return CardLocalizationResult(warped_bgr=resized, cropped_found=False, quad_points=None)
