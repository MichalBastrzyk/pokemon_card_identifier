from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from pokemon_card_identifier.data_models import CardRecord

API_BASE = "https://api.pokemontcg.io/v2"


def _headers(api_key_env: str = "POKEMONTCG_API_KEY") -> dict[str, str]:
    key = os.getenv(api_key_env, "").strip()
    return {"X-Api-Key": key} if key else {}


def _record_from_api(card: dict[str, Any], image_path: str = "") -> CardRecord:
    set_obj = card.get("set") or {}
    images = card.get("images") or {}
    return CardRecord(
        card_id=str(card.get("id", "")),
        name=str(card.get("name", "")),
        set_id=str(set_obj.get("id", "")),
        set_name=str(set_obj.get("name", "")),
        number=str(card.get("number", "")),
        local_id=str(card.get("number", "")),
        language="en",
        rarity=str(card.get("rarity", "")),
        image_url=str(images.get("large") or images.get("small") or ""),
        image_path=image_path,
        source="pokemontcg",
        variants={
            "supertype": card.get("supertype"),
            "subtypes": card.get("subtypes"),
            "types": card.get("types"),
        },
        raw=card,
    )


def fetch_cards(
    query: str | None = None,
    page_size: int = 250,
    max_cards: int | None = None,
    api_key_env: str = "POKEMONTCG_API_KEY",
    sleep_s: float = 0.15,
) -> list[CardRecord]:
    session = requests.Session()
    session.headers.update(_headers(api_key_env))
    page = 1
    records: list[CardRecord] = []
    while True:
        params: dict[str, Any] = {"page": page, "pageSize": page_size}
        if query:
            params["q"] = query
        response = session.get(f"{API_BASE}/cards", params=params, timeout=40)
        response.raise_for_status()
        payload = response.json()
        cards = payload.get("data", [])
        if not cards:
            break
        for card in cards:
            records.append(_record_from_api(card))
            if max_cards and len(records) >= max_cards:
                return records
        total_count = int(payload.get("totalCount", 0) or 0)
        if len(records) >= total_count:
            break
        page += 1
        time.sleep(sleep_s)
    return records


def download_image(url: str, path: Path, timeout: int = 60) -> bool:
    if not url:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return True
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        path.write_bytes(r.content)
        return True
    except Exception:
        return False


def build_reference_csv(
    out_csv: str | Path,
    images_dir: str | Path,
    query: str | None = None,
    max_cards: int | None = None,
    page_size: int = 250,
    api_key_env: str = "POKEMONTCG_API_KEY",
) -> Path:
    out_csv = Path(out_csv)
    images_dir = Path(images_dir)
    records = fetch_cards(query=query, max_cards=max_cards, page_size=page_size, api_key_env=api_key_env)
    rows = []
    for record in tqdm(records, desc="Downloading reference card images"):
        suffix = ".jpg"
        image_path = images_dir / f"{record.source}_{record.card_id}{suffix}"
        ok = download_image(record.image_url, image_path)
        if ok:
            record.image_path = str(image_path)
        rows.append(record.to_dict())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv
