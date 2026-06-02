from __future__ import annotations

import cv2
import numpy as np


def blur_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def glare_score(image_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)
    bright = value > 245
    low_sat = saturation < 45
    glare = bright & low_sat
    return float(glare.mean())


def exposure_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    clipped_dark = (gray < 5).mean()
    clipped_bright = (gray > 250).mean()
    return float(1.0 - min(1.0, clipped_dark + clipped_bright))


def crop_quality(image_bgr: np.ndarray) -> dict[str, float]:
    return {
        "blur": blur_score(image_bgr),
        "glare": glare_score(image_bgr),
        "exposure": exposure_score(image_bgr),
    }
