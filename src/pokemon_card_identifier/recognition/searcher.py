from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

from pokemon_card_identifier.data_models import CardRecord, CandidateMatch
from pokemon_card_identifier.recognition.embedders import EmbedderFactory
from pokemon_card_identifier.recognition.index_builder import record_from_row
from pokemon_card_identifier.recognition.rerank import rerank_candidates
from pokemon_card_identifier.recognition.vector_index import load_index


class CardSearcher:
    def __init__(
        self,
        index_dir: str | Path,
        embedder_name: str = "auto",
        backend: str = "auto",
        top_k: int = 5,
    ) -> None:
        index_dir = Path(index_dir)
        self.index = load_index(index_dir, backend=backend)
        self.meta = pd.read_csv(index_dir / "cards_meta.csv").fillna("")
        self.embedder = EmbedderFactory(embedder_name).create()
        self.top_k = top_k

    def search(self, crop_bgr, ocr_text: str | None = None, top_k: int | None = None) -> list[CandidateMatch]:
        top_k = top_k or self.top_k
        query = self.embedder.encode_image(crop_bgr)
        scores, ids = self.index.search(query.astype("float32"), top_k)
        records: list[CardRecord] = []
        visual_scores: list[float] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            records.append(record_from_row(self.meta.iloc[int(idx)].to_dict()))
            visual_scores.append(float(score))
        return rerank_candidates(records, visual_scores, ocr_text=ocr_text)
