#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
python -m src.submit_kaggle --file outputs/submissions/submission.csv --message "codespaces baseline"
