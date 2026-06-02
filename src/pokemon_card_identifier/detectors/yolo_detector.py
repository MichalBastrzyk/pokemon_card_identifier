from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pokemon_card_identifier.data_models import CardDetection
from pokemon_card_identifier.vision.geometry import order_quad, polygon_to_quad


class YoloSegDetector:
    """Ultralytics YOLO segmentation / OBB wrapper.

    It returns quads, not raw boxes, because the rest of the project cares about
    perspective rectification. Segmentation masks are preferred; OBB and boxes are
    used as fallbacks when a different model is supplied.
    """

    def __init__(
        self,
        weights: str | Path,
        confidence: float = 0.20,
        iou: float = 0.50,
        image_size: int = 1280,
        max_detections: int = 12,
    ) -> None:
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Install ML dependencies with: uv sync --extra ml") from exc
        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.max_detections = max_detections

    def detect(self, image_bgr: np.ndarray) -> list[CardDetection]:
        result = self.model.predict(
            image_bgr,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            max_det=self.max_detections,
            retina_masks=True,
            verbose=False,
        )[0]
        detections: list[CardDetection] = []

        if getattr(result, "masks", None) is not None and result.masks is not None:
            boxes_conf = []
            if getattr(result, "boxes", None) is not None and result.boxes is not None:
                try:
                    boxes_conf = result.boxes.conf.detach().cpu().numpy().tolist()
                except Exception:
                    boxes_conf = []
            for i, poly in enumerate(result.masks.xy):
                if len(poly) < 4:
                    continue
                quad = polygon_to_quad(np.asarray(poly, dtype=np.float32))
                score = float(boxes_conf[i]) if i < len(boxes_conf) else 1.0
                detections.append(
                    CardDetection(
                        quad=order_quad(quad).tolist(),
                        score=score,
                        source="yolo_seg",
                        mask_points=np.asarray(poly, dtype=np.float32).reshape(-1, 2).tolist(),
                    )
                )
            return detections

        if getattr(result, "obb", None) is not None and result.obb is not None:
            try:
                quads = result.obb.xyxyxyxy.detach().cpu().numpy()
                confs = result.obb.conf.detach().cpu().numpy().tolist()
                for i, quad in enumerate(quads):
                    detections.append(
                        CardDetection(
                            quad=order_quad(quad.reshape(4, 2)).tolist(),
                            score=float(confs[i]) if i < len(confs) else 1.0,
                            source="yolo_obb",
                        )
                    )
                return detections
            except Exception:
                pass

        if getattr(result, "boxes", None) is not None and result.boxes is not None:
            try:
                xyxy = result.boxes.xyxy.detach().cpu().numpy()
                confs = result.boxes.conf.detach().cpu().numpy().tolist()
                for i, box in enumerate(xyxy):
                    x0, y0, x1, y1 = box.tolist()
                    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
                    detections.append(
                        CardDetection(
                            quad=order_quad(quad).tolist(),
                            score=float(confs[i]) if i < len(confs) else 1.0,
                            source="yolo_box",
                        )
                    )
            except Exception:
                return []
        return detections


def train_yolo_seg(
    data_yaml: str | Path,
    model_name: str = "yolo26n-seg.pt",
    epochs: int = 100,
    image_size: int = 1024,
    batch: int = 8,
    project: str = "runs",
    name: str = "pokemon_cards_seg",
    device: str | int | None = None,
) -> None:
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install ML dependencies with: uv sync --extra ml") from exc
    model = YOLO(model_name)
    train_kwargs = dict(
        data=str(data_yaml),
        imgsz=image_size,
        epochs=epochs,
        batch=batch,
        project=project,
        name=name,
        patience=25,
        degrees=7.0,
        translate=0.06,
        scale=0.18,
        shear=1.0,
        perspective=0.0012,
        fliplr=0.0,
        mosaic=0.15,
        close_mosaic=15,
    )
    if device is not None:
        train_kwargs["device"] = device
    model.train(**train_kwargs)


def export_yolo(weights: str | Path, fmt: str = "onnx", imgsz: int = 1024) -> None:
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install ML dependencies with: uv sync --extra ml") from exc
    model = YOLO(str(weights))
    model.export(format=fmt, imgsz=imgsz)
