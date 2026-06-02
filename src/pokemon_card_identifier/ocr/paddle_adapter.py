from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class OCRResult:
    text: str
    confidence: float
    raw: object | None = None


class PaddleOCRAdapter:
    def __init__(self, lang: str = "en") -> None:
        try:
            from paddleocr import PaddleOCR
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Install OCR dependencies with: uv sync --extra ocr") from exc
        self.ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

    def run(self, image_bgr: np.ndarray) -> OCRResult:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self.ocr.ocr(rgb, cls=True)
        texts = []
        confs = []
        for page in result or []:
            for item in page or []:
                if len(item) >= 2 and isinstance(item[1], (tuple, list)):
                    text, conf = item[1][0], float(item[1][1])
                    texts.append(str(text))
                    confs.append(conf)
        return OCRResult(text="\n".join(texts), confidence=float(np.mean(confs)) if confs else 0.0, raw=result)


def collector_number_regions(crop_bgr: np.ndarray) -> list[np.ndarray]:
    h, w = crop_bgr.shape[:2]
    bottom = crop_bgr[int(0.82 * h): h, :]
    bottom_left = crop_bgr[int(0.80 * h): h, : int(0.45 * w)]
    bottom_right = crop_bgr[int(0.80 * h): h, int(0.45 * w): w]
    title = crop_bgr[: int(0.20 * h), :]
    return [bottom, bottom_left, bottom_right, title]


class MultiRegionOCR:
    def __init__(self, languages: list[str]) -> None:
        # Paddle uses language names such as 'en' and 'japan'. Try all requested languages.
        self.adapters = [PaddleOCRAdapter(lang=lang) for lang in languages]

    def run(self, crop_bgr: np.ndarray) -> OCRResult:
        all_text = []
        confs = []
        raw = []
        for region in collector_number_regions(crop_bgr):
            for adapter in self.adapters:
                try:
                    result = adapter.run(region)
                except Exception:
                    continue
                if result.text:
                    all_text.append(result.text)
                    confs.append(result.confidence)
                    raw.append(result.raw)
        return OCRResult(
            text="\n".join(all_text),
            confidence=float(np.mean(confs)) if confs else 0.0,
            raw=raw,
        )
