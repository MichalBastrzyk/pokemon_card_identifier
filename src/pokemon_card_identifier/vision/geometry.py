from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pokemon_card_identifier.constants import CARD_ASPECT, DEFAULT_OUTPUT_HEIGHT


@dataclass(slots=True)
class QuadMetrics:
    area: float
    width: float
    height: float
    ratio_score: float
    edge_support: float = 0.0


def order_quad(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(d)]
    ordered[3] = pts[np.argmax(d)]
    return ordered


def polygon_to_quad(points: np.ndarray) -> np.ndarray:
    poly = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(poly) < 4:
        raise ValueError("A polygon needs at least four points")
    hull = cv2.convexHull(poly)
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.015 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        quad = approx.reshape(4, 2)
    else:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return order_quad(quad)


def shrink_or_expand_quad(quad: np.ndarray, scale: float, image_shape: tuple[int, int]) -> np.ndarray:
    quad = order_quad(quad)
    center = quad.mean(axis=0)
    moved = center + (quad - center) * float(scale)
    h, w = image_shape[:2]
    moved[:, 0] = np.clip(moved[:, 0], 0, w - 1)
    moved[:, 1] = np.clip(moved[:, 1], 0, h - 1)
    return moved.astype(np.float32)


def add_quad_padding(quad: np.ndarray, padding: float, image_shape: tuple[int, int]) -> np.ndarray:
    return shrink_or_expand_quad(quad, 1.0 + padding, image_shape)


def quad_area(quad: np.ndarray) -> float:
    return float(cv2.contourArea(order_quad(quad).astype(np.float32)))


def side_lengths(quad: np.ndarray) -> tuple[float, float]:
    q = order_quad(quad)
    top = np.linalg.norm(q[1] - q[0])
    right = np.linalg.norm(q[2] - q[1])
    bottom = np.linalg.norm(q[2] - q[3])
    left = np.linalg.norm(q[3] - q[0])
    return float((top + bottom) / 2.0), float((left + right) / 2.0)


def ratio_score(quad: np.ndarray, target: float = CARD_ASPECT) -> float:
    width, height = side_lengths(quad)
    if min(width, height) <= 1e-6:
        return 0.0
    ratio = min(width, height) / max(width, height)
    err = abs(ratio - target) / target
    return float(max(0.0, 1.0 - err))


def sample_line_points(p1: np.ndarray, p2: np.ndarray, n: int = 100) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return p1[None, :] * (1.0 - t[:, None]) + p2[None, :] * t[:, None]


def edge_support_score(quad: np.ndarray, edge_map: np.ndarray, radius: int = 3) -> float:
    h, w = edge_map.shape[:2]
    q = order_quad(quad)
    total = 0.0
    for i in range(4):
        pts = sample_line_points(q[i], q[(i + 1) % 4], 90)
        hits = 0
        for x, y in pts:
            xi, yi = int(round(float(x))), int(round(float(y)))
            x0, x1 = max(0, xi - radius), min(w, xi + radius + 1)
            y0, y1 = max(0, yi - radius), min(h, yi + radius + 1)
            if edge_map[y0:y1, x0:x1].any():
                hits += 1
        total += hits / len(pts)
    return float(total / 4.0)


def quad_metrics(quad: np.ndarray, edge_map: np.ndarray | None = None) -> QuadMetrics:
    width, height = side_lengths(quad)
    return QuadMetrics(
        area=quad_area(quad),
        width=width,
        height=height,
        ratio_score=ratio_score(quad),
        edge_support=edge_support_score(quad, edge_map) if edge_map is not None else 0.0,
    )


def warp_card(
    image_bgr: np.ndarray,
    quad: np.ndarray,
    output_height: int = DEFAULT_OUTPUT_HEIGHT,
    padding: float = 0.0,
) -> np.ndarray:
    if padding:
        quad = add_quad_padding(quad, padding, image_bgr.shape)
    quad = order_quad(quad)
    output_width = int(round(output_height * CARD_ASPECT))
    dst = np.array(
        [[0, 0], [output_width - 1, 0], [output_width - 1, output_height - 1], [0, output_height - 1]],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    crop = cv2.warpPerspective(image_bgr, m, (output_width, output_height))
    return crop


def bbox_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def quad_bbox(quad: np.ndarray) -> tuple[float, float, float, float]:
    q = order_quad(quad)
    return (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max()))


def dedupe_quads(quads: list[tuple[np.ndarray, float, str]], iou_threshold: float = 0.75) -> list[tuple[np.ndarray, float, str]]:
    kept: list[tuple[np.ndarray, float, str]] = []
    for quad, score, source in sorted(quads, key=lambda item: item[1], reverse=True):
        bb = quad_bbox(quad)
        if any(bbox_iou_xyxy(bb, quad_bbox(existing[0])) >= iou_threshold for existing in kept):
            continue
        kept.append((quad, score, source))
    return kept
