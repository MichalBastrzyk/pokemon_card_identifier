from __future__ import annotations

from pokemon_card_identifier.data_models import CardRecord
from pokemon_card_identifier.recognition.rerank import extract_collector_number, rerank_candidates


def test_extract_collector_number():
    assert extract_collector_number("225/191") == "225"
    assert extract_collector_number("023 / 088") == "23"


def test_rerank_prefers_collector_match():
    records = [
        CardRecord(card_id="a", name="A", number="1"),
        CardRecord(card_id="b", name="B", number="225"),
    ]
    out = rerank_candidates(records, [0.80, 0.75], ocr_text="225/191")
    assert out[0].card.card_id == "b"
