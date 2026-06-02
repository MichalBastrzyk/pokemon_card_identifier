from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class CardDetection:
    quad: list[list[float]]
    score: float
    source: str
    label: str = "pokemon_card"
    mask_points: list[list[float]] | None = None
    crop_path: str | None = None
    debug_path: str | None = None
    quality: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CardRecord:
    card_id: str
    name: str
    set_id: str = ""
    set_name: str = ""
    number: str = ""
    local_id: str = ""
    language: str = "en"
    rarity: str = ""
    image_url: str = ""
    image_path: str = ""
    source: str = ""
    variants: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CandidateMatch:
    card: CardRecord
    visual_score: float
    ocr_bonus: float = 0.0
    text_bonus: float = 0.0
    final_score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["card"] = self.card.to_dict()
        return data


@dataclass(slots=True)
class PredictionResult:
    source_path: str
    detections: list[CardDetection]
    matches: list[list[CandidateMatch]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "detections": [d.to_dict() for d in self.detections],
            "matches": [[m.to_dict() for m in per_card] for per_card in self.matches],
            "warnings": self.warnings,
        }


@dataclass(slots=True)
class RunPaths:
    output_dir: Path
    crops_dir: Path
    debug_dir: Path
    metadata_dir: Path

    @classmethod
    def create(cls, output_dir: Path) -> "RunPaths":
        crops_dir = output_dir / "crops"
        debug_dir = output_dir / "debug"
        metadata_dir = output_dir / "metadata"
        for path in (output_dir, crops_dir, debug_dir, metadata_dir):
            path.mkdir(parents=True, exist_ok=True)
        return cls(output_dir=output_dir, crops_dir=crops_dir, debug_dir=debug_dir, metadata_dir=metadata_dir)
