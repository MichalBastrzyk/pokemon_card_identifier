from __future__ import annotations

from pathlib import Path

import numpy as np

from pokemon_card_identifier.config import DetectorConfig
from pokemon_card_identifier.data_models import CardDetection
from pokemon_card_identifier.detectors.classical_detector import ClassicalDetector
from pokemon_card_identifier.detectors.yolo_detector import YoloSegDetector
from pokemon_card_identifier.vision.geometry import bbox_iou_xyxy, quad_bbox


def _dedupe_detections(dets: list[CardDetection], iou_threshold: float = 0.72) -> list[CardDetection]:
    kept: list[CardDetection] = []
    for det in sorted(dets, key=lambda d: d.score, reverse=True):
        bb = quad_bbox(np.asarray(det.quad, dtype=np.float32))
        if any(bbox_iou_xyxy(bb, quad_bbox(np.asarray(k.quad, dtype=np.float32))) > iou_threshold for k in kept):
            continue
        kept.append(det)
    return kept


class AutoDetector:
    """Production detector with YOLO first and classical fallback."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.classical = ClassicalDetector(max_size=config.image_size, max_detections=config.max_detections)
        self.yolo = None
        if config.mode in {"auto", "yolo"} and Path(config.weights).exists():
            self.yolo = YoloSegDetector(
                config.weights,
                confidence=config.confidence,
                iou=config.iou,
                image_size=config.image_size,
                max_detections=config.max_detections,
            )
        elif config.mode == "yolo":
            raise FileNotFoundError(f"YOLO weights not found: {config.weights}")

    def detect(self, image_bgr: np.ndarray) -> list[CardDetection]:
        if self.config.mode == "classical":
            return self.classical.detect(image_bgr)

        detections: list[CardDetection] = []
        if self.yolo is not None:
            detections.extend(self.yolo.detect(image_bgr))

        if self.config.use_classical_fallback and (not detections or self.config.mode == "auto"):
            detections.extend(self.classical.detect(image_bgr))

        return _dedupe_detections(detections)[: self.config.max_detections]
