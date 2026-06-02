from __future__ import annotations

import json
from pathlib import Path

import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm

from pokemon_card_identifier.data_models import CardRecord
from pokemon_card_identifier.recognition.embedders import EmbedderFactory
from pokemon_card_identifier.recognition.vector_index import create_index


def record_from_row(row: dict) -> CardRecord:
    variants = row.get("variants", {})
    if isinstance(variants, str):
        try:
            variants = json.loads(variants)
        except Exception:
            variants = {}
    return CardRecord(
        card_id=str(row.get("card_id", "")),
        name=str(row.get("name", "")),
        set_id=str(row.get("set_id", "")),
        set_name=str(row.get("set_name", "")),
        number=str(row.get("number", "")),
        local_id=str(row.get("local_id", "")),
        language=str(row.get("language", "en")),
        rarity=str(row.get("rarity", "")),
        image_url=str(row.get("image_url", "")),
        image_path=str(row.get("image_path", "")),
        source=str(row.get("source", "")),
        variants=variants,
    )


def build_reference_index(
    references_csv: str | Path,
    index_dir: str | Path,
    embedder_name: str = "auto",
    backend: str = "auto",
) -> Path:
    references_csv = Path(references_csv)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(references_csv).fillna("")
    if "image_path" not in df.columns:
        raise ValueError("references_csv must contain image_path")

    embedder = EmbedderFactory(embedder_name).create()
    vectors = []
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Embedding reference cards"):
        image_path = Path(str(row.get("image_path", "")))
        if not image_path.exists():
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        vec = embedder.encode_image(image)
        vectors.append(vec)
        rows.append(dict(row))

    if not vectors:
        raise RuntimeError("No reference images were embedded. Check refs/cards.csv and image paths.")

    matrix = np.stack(vectors).astype("float32")
    index = create_index(backend, matrix.shape[1])
    index.add(matrix)

    # Save both metadata and backend-specific vector index.
    pd.DataFrame(rows).to_csv(index_dir / "cards_meta.csv", index=False)
    (index_dir / "index_info.json").write_text(
        json.dumps({"embedder": embedder_name, "backend_requested": backend, "count": len(rows)}, indent=2),
        encoding="utf-8",
    )

    try:
        index.save(index_dir / "cards.faiss")
        return index_dir / "cards.faiss"
    except Exception:
        index.save(index_dir / "cards.npz")
        return index_dir / "cards.npz"
