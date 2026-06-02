from __future__ import annotations

from typing import Protocol

import numpy as np

from pokemon_card_identifier.data_models import CardDetection


class CardDetector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[CardDetection]:
        ...
