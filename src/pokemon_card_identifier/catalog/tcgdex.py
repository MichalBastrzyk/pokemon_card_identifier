from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from pokemon_card_identifier.data_models import CardRecord

API_BASE = "https://api.tcgdex.net/v2"


def _image_candidates(image_base: str) -> list[str]:
    if not image_base:
        return []
    if image_base.endswith((".jpg", ".jpeg", ".png", ".webp")):
        return [image_base]
    return [f"{image_base}/high.webp", f"{image_base}/high.png", f"{image_base}.webp", f"{image_base}.png"]


def download_first_image(urls: list[str], path: Path, timeout: int = 60) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return True
    for url in urls:
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200 and r.content:
                path.write_bytes(r.content)
                return True
        except Exception:
            continue
    return False


def fetch_card_detail(card_id: str, language: str = "en") -> dict[str, Any]:
    r = requests.get(f"{API_BASE}/{language}/cards/{card_id}", timeout=40)
    r.raise_for_status()
    return r.json()


def fetch_cards(language: str = "en", max_cards: int | None = None, sleep_s: float = 0.05) -> list[dict[str, Any]]:
    r = requests.get(f"{API_BASE}/{language}/cards", timeout=60)
    r.raise_for_status()
    listing = r.json()
    cards: list[dict[str, Any]] = []
    for item in tqdm(listing[:max_cards] if max_cards else listing, desc="Fetching TCGdex card details"):
        card_id = str(item.get("id") or "")
        if not card_id:
            continue
        try:
            cards.append(fetch_card_detail(card_id, language=language))
            time.sleep(sleep_s)
        except Exception:
            continue
    return cards


def _record_from_api(card: dict[str, Any], language: str, image_path: str = "") -> CardRecord:
    set_obj = card.get("set") or {}
    image = str(card.get("image") or "")
    return CardRecord(
        card_id=str(card.get("id", "")),
        name=str(card.get("name", "")),
        set_id=str(set_obj.get("id", "")),
        set_name=str(set_obj.get("name", "")),
        number=str(card.get("localId") or card.get("number") or ""),
        local_id=str(card.get("localId") or ""),
        language=language,
        rarity=str(card.get("rarity", "")),
        image_url=image,
        image_path=image_path,
        source="tcgdex",
        variants=card.get("variants") or {},
        raw=card,
    )


def build_reference_csv(
    out_csv: str | Path,
    images_dir: str | Path,
    language: str = "en",
    max_cards: int | None = None,
) -> Path:
    out_csv = Path(out_csv)
    images_dir = Path(images_dir)
    cards = fetch_cards(language=language, max_cards=max_cards)
    rows = []
    for card in tqdm(cards, desc="Downloading TCGdex images"):
        record = _record_from_api(card, language=language)
        image_path = images_dir / f"{record.source}_{language}_{record.card_id}.webp"
        ok = download_first_image(_image_candidates(record.image_url), image_path)
        if ok:
            record.image_path = str(image_path)
        rows.append(record.to_dict())
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv
