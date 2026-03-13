#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
kaggle competitions download -c birdclef-2026 -p data/raw
unzip -q -o data/raw/birdclef-2026.zip -d data/birdclef-2026 || true
