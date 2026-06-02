#!/usr/bin/env bash
set -euo pipefail
uv sync --extra ml
uv run pci train-detector --data datasets/pokemon_cards/data.yaml --model yolo26n-seg.pt --epochs 100 --imgsz 1024 --batch 8
