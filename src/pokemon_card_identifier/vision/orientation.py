from __future__ import annotations

import cv2
import numpy as np


def _horizontal_text_like_score(image_bgr: np.ndarray) -> float:
    """Fast OCR-free orientation heuristic: reward horizontal edges in title/bottom bands."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    bands = [gray[int(0.03*h):int(0.22*h), :], gray[int(0.78*h):int(0.97*h), :]]
    score = 0.0
    for band in bands:
        if band.size == 0:
            continue
        sx = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)
        # text strokes and card rules are usually stronger horizontally when upright
        score += float(np.mean(np.abs(sx)) - 0.65 * np.mean(np.abs(sy)))
    return score


def rotate_crop(image_bgr: np.ndarray, turns_clockwise: int) -> np.ndarray:
    turns_clockwise = turns_clockwise % 4
    if turns_clockwise == 0:
        return image_bgr
    if turns_clockwise == 1:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if turns_clockwise == 2:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)


def auto_orient_crop(image_bgr: np.ndarray) -> tuple[np.ndarray, int, dict[str, float]]:
    scores = {}
    best_turns = 0
    best_score = -1e18
    for turns in range(4):
        rotated = rotate_crop(image_bgr, turns)
        # Pokemon cards are portrait; penalize landscape candidates.
        portrait_bonus = 25.0 if rotated.shape[0] >= rotated.shape[1] else -25.0
        score = _horizontal_text_like_score(rotated) + portrait_bonus
        scores[str(turns * 90)] = float(score)
        if score > best_score:
            best_score = score
            best_turns = turns
    return rotate_crop(image_bgr, best_turns), best_turns * 90, scores
