from __future__ import annotations

import re

from pokemon_card_identifier.data_models import CandidateMatch, CardRecord

COLLECTOR_RE = re.compile(r"(?P<num>[A-Za-z0-9]{1,4})\s*/\s*(?P<total>\d{1,4})")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def extract_collector_number(text: str) -> str | None:
    match = COLLECTOR_RE.search(text or "")
    if not match:
        return None
    return match.group("num").lower().lstrip("0") or match.group("num").lower()


def rerank_candidates(
    records: list[CardRecord],
    scores: list[float],
    ocr_text: str | None = None,
    collector_bonus: float = 0.12,
    name_bonus: float = 0.04,
) -> list[CandidateMatch]:
    text = normalize_text(ocr_text or "")
    collector = extract_collector_number(text)
    out: list[CandidateMatch] = []
    for record, visual in zip(records, scores):
        ocr_bonus = 0.0
        text_bonus = 0.0
        reasons: list[str] = []
        number = str(record.number or record.local_id or "").lower().lstrip("0")
        if collector and number and collector == number:
            ocr_bonus += collector_bonus
            reasons.append(f"collector_number_match:{collector}")
        name = normalize_text(record.name)
        if name and len(name) >= 4 and name in text:
            text_bonus += name_bonus
            reasons.append("name_seen_in_ocr")
        final = float(visual + ocr_bonus + text_bonus)
        out.append(
            CandidateMatch(
                card=record,
                visual_score=float(visual),
                ocr_bonus=float(ocr_bonus),
                text_bonus=float(text_bonus),
                final_score=final,
                reasons=reasons,
            )
        )
    return sorted(out, key=lambda m: m.final_score, reverse=True)
