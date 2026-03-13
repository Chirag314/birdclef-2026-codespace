#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
python -m src.train_baseline --config configs/baseline.yaml --data-dir data/birdclef-2026
python -m src.infer_submit --model-path outputs/models/baseline_best.pt --data-dir data/birdclef-2026
