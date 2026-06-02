from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class DetectorConfig:
    mode: str = "auto"  # auto, yolo, classical
    weights: str = "runs/pokemon_cards_seg/weights/best.pt"
    yolo_model: str = "yolo26n-seg.pt"
    confidence: float = 0.20
    iou: float = 0.50
    max_detections: int = 12
    image_size: int = 1024
    use_classical_fallback: bool = True


@dataclass(slots=True)
class RectifierConfig:
    output_height: int = 1024
    padding: float = 0.015
    auto_orient: bool = True
    save_crops: bool = True
    save_debug: bool = True


@dataclass(slots=True)
class RecognitionConfig:
    enabled: bool = True
    index_dir: str = "index"
    references_csv: str = "refs/cards.csv"
    backend: str = "auto"  # auto, faiss, numpy
    embedder: str = "timm-dinov2"  # timm-dinov2, colorhash
    top_k: int = 5
    min_score: float = 0.0


@dataclass(slots=True)
class OCRConfig:
    enabled: bool = False
    languages: list[str] = field(default_factory=lambda: ["en", "japan"])
    collector_number_bonus: float = 0.12
    name_bonus: float = 0.04


@dataclass(slots=True)
class CatalogConfig:
    source: str = "pokemontcg"  # pokemontcg, tcgdex
    language: str = "en"
    page_size: int = 250
    max_cards: int | None = None
    api_key_env: str = "POKEMONTCG_API_KEY"


@dataclass(slots=True)
class AppConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    rectifier: RectifierConfig = field(default_factory=RectifierConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)


def _update_dataclass(obj: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        if not hasattr(obj, key):
            continue
        current = getattr(obj, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(obj, key, value)
    return obj


def load_config(path: str | Path | None = None) -> AppConfig:
    config = AppConfig()
    if path is None:
        return config
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return _update_dataclass(config, data)
