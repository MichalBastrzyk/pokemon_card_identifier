from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def score_result(result: dict) -> tuple[float, list[str]]:
    reasons: list[str] = []
    score = 0.0
    detections = result.get("detections", []) or []
    matches = result.get("matches", []) or []
    if not detections:
        score += 10.0
        reasons.append("no_detection")
    for det in detections:
        det_score = float(det.get("score", 0.0) or 0.0)
        if det_score < 0.45:
            score += 2.0
            reasons.append("low_detector_score")
        q = det.get("quality", {}) or {}
        glare = float(q.get("glare", 0.0) or 0.0)
        blur = float(q.get("blur", 999.0) or 999.0)
        if glare > 0.03:
            score += 1.5
            reasons.append("glare")
        if blur < 80:
            score += 1.5
            reasons.append("blur")
    if detections and not matches:
        score += 1.0
        reasons.append("no_recognition")
    for per_card in matches:
        if not per_card:
            score += 1.0
            reasons.append("empty_match_list")
            continue
        top = float(per_card[0].get("final_score", 0.0) or 0.0)
        if top < 0.35:
            score += 2.0
            reasons.append("low_match_score")
        if len(per_card) > 1:
            second = float(per_card[1].get("final_score", 0.0) or 0.0)
            if top - second < 0.03:
                score += 1.0
                reasons.append("ambiguous_match")
    return score, sorted(set(reasons))


def select_hard_examples(metadata_dir: str | Path, output_csv: str | Path, max_items: int = 200) -> Path:
    metadata_dir = Path(metadata_dir)
    rows = []
    for path in metadata_dir.glob("*_result.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        score, reasons = score_result(data)
        rows.append(
            {
                "hard_score": score,
                "reasons": ";".join(reasons),
                "source_path": data.get("source_path", ""),
                "metadata_path": str(path),
                "detections": len(data.get("detections", []) or []),
            }
        )
    df = pd.DataFrame(rows).sort_values("hard_score", ascending=False).head(max_items)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return output_csv
