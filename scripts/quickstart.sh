#!/usr/bin/env bash
set -euo pipefail
uv sync
uv run pci bootstrap --input data/raw --output data/output
