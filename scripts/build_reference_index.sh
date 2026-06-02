#!/usr/bin/env bash
set -euo pipefail
uv sync --extra ml
uv run pci download-catalog --source pokemontcg --output-csv refs/cards.csv --images-dir refs/images --max-cards 500
uv run pci build-index --references-csv refs/cards.csv --index-dir index --embedder auto --backend auto
