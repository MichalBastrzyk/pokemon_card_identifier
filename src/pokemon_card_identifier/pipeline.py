from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pokemon_card_identifier.config import AppConfig, load_config
from pokemon_card_identifier.data_models import PredictionResult, RunPaths
from pokemon_card_identifier.detectors.ensemble import AutoDetector
from pokemon_card_identifier.ocr.paddle_adapter import MultiRegionOCR
from pokemon_card_identifier.recognition.searcher import CardSearcher
from pokemon_card_identifier.vision.geometry import add_quad_padding, order_quad, warp_card
from pokemon_card_identifier.vision.orientation import auto_orient_crop
from pokemon_card_identifier.vision.quality import crop_quality


class PokemonCardPipeline:
    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config(None)
        self.detector = AutoDetector(self.config.detector)
        self.searcher = None
        self.ocr = None

        if self.config.recognition.enabled:
            index_dir = Path(self.config.recognition.index_dir)
            if index_dir.exists() and (index_dir / "cards_meta.csv").exists():
                try:
                    self.searcher = CardSearcher(
                        index_dir=index_dir,
                        embedder_name=self.config.recognition.embedder,
                        backend=self.config.recognition.backend,
                        top_k=self.config.recognition.top_k,
                    )
                except Exception as exc:
                    # Recognition should not break detection/rectification in early project stages.
                    self.searcher = None
                    self._recognition_error = str(exc)
            else:
                self._recognition_error = f"Index not found: {index_dir}"

        if self.config.ocr.enabled:
            try:
                self.ocr = MultiRegionOCR(self.config.ocr.languages)
            except Exception as exc:
                self.ocr = None
                self._ocr_error = str(exc)

    @classmethod
    def from_config_file(cls, path: str | Path | None) -> "PokemonCardPipeline":
        return cls(load_config(path))

    def process_image(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        save_debug: bool | None = None,
    ) -> PredictionResult:
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        paths = RunPaths.create(output_dir)
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        save_debug = self.config.rectifier.save_debug if save_debug is None else save_debug
        detections = self.detector.detect(image)
        warnings: list[str] = []
        if hasattr(self, "_recognition_error"):
            warnings.append(f"recognition_disabled:{self._recognition_error}")
        if hasattr(self, "_ocr_error"):
            warnings.append(f"ocr_disabled:{self._ocr_error}")

        all_matches = []
        for idx, det in enumerate(detections):
            quad = np.asarray(det.quad, dtype=np.float32)
            quad = add_quad_padding(quad, self.config.rectifier.padding, image.shape)
            crop = warp_card(image, quad, output_height=self.config.rectifier.output_height)
            rotation_degrees = 0
            orientation_scores = {}
            if self.config.rectifier.auto_orient:
                crop, rotation_degrees, orientation_scores = auto_orient_crop(crop)

            quality = crop_quality(crop)
            quality["rotation_degrees"] = float(rotation_degrees)
            det.quality = quality

            crop_path = paths.crops_dir / f"{image_path.stem}_card_{idx:02d}.png"
            if self.config.rectifier.save_crops:
                cv2.imwrite(str(crop_path), crop)
                det.crop_path = str(crop_path)

            ocr_text = None
            if self.ocr is not None:
                ocr_result = self.ocr.run(crop)
                ocr_text = ocr_result.text
                quality["ocr_confidence"] = float(ocr_result.confidence)

            matches = []
            if self.searcher is not None:
                matches = self.searcher.search(crop, ocr_text=ocr_text, top_k=self.config.recognition.top_k)
            all_matches.append(matches)

            if save_debug:
                debug = image.copy()
                pts = order_quad(quad).astype(np.int32)
                cv2.polylines(debug, [pts], True, (0, 255, 0), 5)
                for label, (x, y) in zip(["TL", "TR", "BR", "BL"], pts):
                    cv2.circle(debug, (int(x), int(y)), 8, (0, 0, 255), -1)
                    cv2.putText(debug, label, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                debug_path = paths.debug_dir / f"{image_path.stem}_card_{idx:02d}_debug.jpg"
                cv2.imwrite(str(debug_path), debug)
                det.debug_path = str(debug_path)

            det.quad = order_quad(quad).tolist()
            # Store internal orientation evidence in quality for QA.
            det.quality["orientation_scores_json"] = 0.0
            if orientation_scores:
                (paths.metadata_dir / f"{image_path.stem}_card_{idx:02d}_orientation.json").write_text(
                    json.dumps(orientation_scores, indent=2), encoding="utf-8"
                )

        result = PredictionResult(
            source_path=str(image_path),
            detections=detections,
            matches=all_matches,
            warnings=warnings,
        )
        metadata_path = paths.metadata_dir / f"{image_path.stem}_result.json"
        metadata_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return result
