from __future__ import annotations

import cv2
import numpy as np

from pokemon_card_identifier.data_models import CardDetection
from pokemon_card_identifier.vision.geometry import (
    dedupe_quads,
    edge_support_score,
    order_quad,
    polygon_to_quad,
    quad_area,
    quad_bbox,
    ratio_score,
    shrink_or_expand_quad,
)


def build_proposal_masks(image_bgr: np.ndarray) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    edges = cv2.Canny(gray, 40, 145)
    kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    kernel9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    masks: list[tuple[str, np.ndarray]] = []

    edge_close = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel5, iterations=2)
    edge_close = cv2.dilate(edge_close, kernel3, iterations=1)
    masks.append(("edges", edge_close))

    _, sat_mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, kernel9, iterations=2)
    masks.append(("saturation", sat_mask))

    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7)
    adaptive = cv2.bitwise_not(adaptive)
    adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel5, iterations=2)
    masks.append(("adaptive", adaptive))

    _, bright = cv2.threshold(val, int(np.percentile(val, 82)), 255, cv2.THRESH_BINARY)
    mixed = cv2.bitwise_or(edge_close, cv2.bitwise_and(sat_mask, cv2.bitwise_not(bright)))
    mixed = cv2.morphologyEx(mixed, cv2.MORPH_CLOSE, kernel9, iterations=2)
    masks.append(("mixed", mixed))

    # A low-saturation light card border often disappears in saturation-only masks.
    _, border_like = cv2.threshold(gray, int(np.percentile(gray, 55)), 255, cv2.THRESH_BINARY)
    border_like = cv2.bitwise_and(border_like, cv2.dilate(edge_close, kernel9, iterations=1))
    border_like = cv2.morphologyEx(border_like, cv2.MORPH_CLOSE, kernel9, iterations=1)
    masks.append(("border_like", border_like))

    return masks, edges


def contour_to_quad(contour: np.ndarray) -> np.ndarray:
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.018 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        return order_quad(approx.reshape(4, 2))
    return polygon_to_quad(contour.reshape(-1, 2))


def contour_rectangularity(contour: np.ndarray) -> float:
    area = cv2.contourArea(contour)
    _, (w, h), _ = cv2.minAreaRect(contour)
    rect_area = max(float(w * h), 1.0)
    return float(np.clip(area / rect_area, 0.0, 1.0))


def center_score(quad: np.ndarray, shape: tuple[int, int]) -> float:
    h, w = shape[:2]
    c = order_quad(quad).mean(axis=0)
    ic = np.array([w / 2.0, h / 2.0], dtype=np.float32)
    return float(1.0 - min(1.0, np.linalg.norm(c - ic) / np.linalg.norm(ic)))


def score_contour(contour: np.ndarray, quad: np.ndarray, edges: np.ndarray, shape: tuple[int, int]) -> float:
    h, w = shape[:2]
    image_area = float(h * w)
    area = quad_area(quad)
    if area < image_area * 0.008 or area > image_area * 0.98:
        return -1.0

    x0, y0, x1, y1 = quad_bbox(quad)
    if x1 - x0 < 35 or y1 - y0 < 35:
        return -1.0

    r = ratio_score(quad)
    rect = contour_rectangularity(contour)
    cover = min(1.0, area / image_area * 6.0)
    center = center_score(quad, shape)

    # Cheap pre-filter before the expensive edge-support sampling.
    cheap = 0.45 * r + 0.25 * rect + 0.20 * cover + 0.10 * center
    if cheap < 0.35:
        return -1.0

    edge = edge_support_score(quad, edges, radius=4)
    return 0.38 * r + 0.30 * edge + 0.16 * rect + 0.12 * cover + 0.04 * center


def line_from_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(points) < 18:
        return None
    pts = points.astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    direction = np.array([float(vx[0]), float(vy[0])], dtype=np.float32)
    point = np.array([float(x0[0]), float(y0[0])], dtype=np.float32)
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return None
    return point, direction / norm


def line_intersection(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    p, r = a
    q, s = b
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(float(denom)) < 1e-6:
        return None
    qp = q - p
    t = (qp[0] * s[1] - qp[1] * s[0]) / denom
    return p + t * r


def refine_quad_with_lines(image_bgr: np.ndarray, quad: np.ndarray, support_mask: np.ndarray | None = None) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 35, 135)
    if support_mask is not None:
        edges = cv2.bitwise_and(edges, support_mask)

    points = np.column_stack(np.nonzero(edges))[:, ::-1]
    if len(points) < 60:
        return order_quad(quad)

    q = order_quad(quad)
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(4):
        p1 = q[i]
        p2 = q[(i + 1) % 4]
        segment = p2 - p1
        seg_len = np.linalg.norm(segment)
        if seg_len < 12:
            return q
        tangent = segment / seg_len
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
        rel = points.astype(np.float32) - p1[None, :]
        proj_t = rel @ tangent
        proj_n = np.abs(rel @ normal)
        strip = max(8.0, seg_len * 0.035)
        mask = (proj_t >= -0.08 * seg_len) & (proj_t <= 1.08 * seg_len) & (proj_n <= strip)
        candidate_pts = points[mask]
        fitted = line_from_points(candidate_pts)
        lines.append(fitted if fitted is not None else (p1, tangent.astype(np.float32)))

    corners: list[np.ndarray] = []
    # corner i is intersection of previous side and current side
    for i in range(4):
        pt = line_intersection(lines[(i - 1) % 4], lines[i])
        if pt is None:
            return q
        corners.append(pt)

    out = np.asarray(corners, dtype=np.float32)
    h, w = image_bgr.shape[:2]
    out[:, 0] = np.clip(out[:, 0], 0, w - 1)
    out[:, 1] = np.clip(out[:, 1], 0, h - 1)
    return order_quad(out)


def polygon_mask(shape: tuple[int, int], quad: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, order_quad(quad).astype(np.int32), 255)
    return mask


def refine_quad_grabcut(image_bgr: np.ndarray, quad: np.ndarray, iterations: int = 3) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = image_bgr.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
    expanded = shrink_or_expand_quad(quad, 1.10, image_bgr.shape)
    shrunken = shrink_or_expand_quad(quad, 0.88, image_bgr.shape)
    gc_mask[polygon_mask(image_bgr.shape, expanded) > 0] = cv2.GC_PR_FGD
    gc_mask[polygon_mask(image_bgr.shape, shrunken) > 0] = cv2.GC_FGD
    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(image_bgr, gc_mask, None, bg, fg, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return order_quad(quad), None

    mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return order_quad(quad), mask
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.005 * h * w:
        return order_quad(quad), mask
    refined = contour_to_quad(best)
    refined = refine_quad_with_lines(image_bgr, refined, mask)
    return refined, mask


def detect_classical_multi(
    image_bgr: np.ndarray,
    max_size: int = 1000,
    max_detections: int = 8,
) -> list[CardDetection]:
    """Classical fallback detector. Good for bootstrapping labels, not a YOLO replacement."""
    original_h, original_w = image_bgr.shape[:2]
    scale = min(1.0, max_size / max(original_h, original_w))
    if scale < 1.0:
        work = cv2.resize(
            image_bgr,
            (int(round(original_w * scale)), int(round(original_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = image_bgr.copy()

    masks, edges = build_proposal_masks(work)
    proposals: list[tuple[np.ndarray, float, str]] = []
    for name, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < 0.006 * work.shape[0] * work.shape[1]:
                continue
            quad = contour_to_quad(contour)
            score = score_contour(contour, quad, edges, work.shape)
            if score >= 0.38:
                proposals.append((quad, score, name))

    # Keep only the strongest proposals before expensive de-duplication/refinement.
    proposals = sorted(proposals, key=lambda item: item[1], reverse=True)[:80]
    proposals = dedupe_quads(proposals, iou_threshold=0.62)[:max_detections]
    detections: list[CardDetection] = []
    for quad, score, source in proposals:
        refined, _mask = refine_quad_grabcut(work, quad)
        final_score = 0.55 * score + 0.45 * (
            0.55 * ratio_score(refined) + 0.45 * edge_support_score(refined, edges)
        )
        if scale < 1.0:
            refined = refined / scale
        detections.append(
            CardDetection(quad=order_quad(refined).tolist(), score=float(final_score), source=f"classical:{source}")
        )

    detections.sort(key=lambda d: d.score, reverse=True)
    return detections[:max_detections]
