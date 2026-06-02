#!/usr/bin/env bash
set -euo pipefail

uv sync --extra ml
uv run pci predict --input "${1:-data/raw}" --output "${2:-data/mvp_output}" --config configs/mvp.yaml
