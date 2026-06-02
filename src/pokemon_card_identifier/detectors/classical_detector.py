from __future__ import annotations

import numpy as np

from pokemon_card_identifier.data_models import CardDetection
from pokemon_card_identifier.vision.classical import detect_classical_multi


class ClassicalDetector:
    def __init__(self, max_size: int = 1400, max_detections: int = 8) -> None:
        self.max_size = max_size
        self.max_detections = max_detections

    def detect(self, image_bgr: np.ndarray) -> list[CardDetection]:
        return detect_classical_multi(
            image_bgr,
            max_size=self.max_size,
            max_detections=self.max_detections,
        )
