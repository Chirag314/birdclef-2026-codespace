# BirdCLEF 2026 — Codespaces-First Baseline

A production-style starter repo for **Kaggle BirdCLEF+ 2026** built for **GitHub Codespaces** and designed to evolve from a clean baseline into a stronger multi-model audio pipeline.

![Roadmap](assets/roadmap.png)

## Why this repo exists

This project is optimized for the way Kaggle audio competitions usually progress:

- start with a **simple, fast, reproducible baseline**
- get **end-to-end training → inference → submission** working first
- keep the code **modular** so you can swap in stronger models later
- make it easy to train bigger models on your desktop and only ship **compact checkpoints** into Kaggle for time-limited inference

## Competition summary

BirdCLEF+ 2026 asks you to identify species from passive acoustic recordings collected in the Pantanal wetlands. The challenge is not just classification accuracy — it is robustness to noisy, real-world, overlapping soundscapes recorded in the wild. The competition evaluates submissions with a macro-averaged ROC-AUC variant that skips classes with no true positives in the evaluation set.

## Repo structure

```text
birdclef2026_codespace/
├── .github/workflows/lint.yml
├── configs/
│   └── baseline.yaml
├── docs/
│   └── IMPROVEMENT_PLAN.md
├── assets/
│   └── roadmap.png
├── scripts/
│   ├── bootstrap.sh
│   ├── download_data.sh
│   ├── run_baseline.sh
│   └── submit.sh
├── src/
│   ├── data/
│   │   ├── audio.py
│   │   ├── dataset.py
│   │   └── io.py
│   ├── inference/
│   │   └── predict.py
│   ├── models/
│   │   └── cnn.py
│   ├── training/
│   │   └── engine.py
│   ├── utils/
│   │   ├── config.py
│   │   └── repro.py
│   ├── infer_submit.py
│   ├── submit_kaggle.py
│   └── train_baseline.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick start

### 1) Create the repo and open Codespaces

```bash
gh repo create birdclef-2026-codespace --public --clone
cd birdclef-2026-codespace
```

Then create a Codespace from GitHub UI or with:

```bash
gh codespace create -r YOUR_USERNAME/birdclef-2026-codespace
```

### 2) Add Kaggle credentials

In Codespaces:

```bash
mkdir -p ~/.kaggle
cat > ~/.kaggle/kaggle.json <<'JSON'
{"username":"YOUR_KAGGLE_USERNAME","key":"YOUR_KAGGLE_KEY"}
JSON
chmod 600 ~/.kaggle/kaggle.json
```

### 3) Install dependencies

```bash
bash scripts/bootstrap.sh
```

### 4) Download competition data

```bash
source .venv/bin/activate
bash scripts/download_data.sh
```

### 5) Train baseline and generate submission

```bash
bash scripts/run_baseline.sh
```

### 6) Submit from Codespaces

```bash
bash scripts/submit.sh
```

## Baseline model

The starter baseline in this repo uses:

- **5-second clip classification**
- **log-mel spectrograms**
- **EfficientNet-B0** backbone from `timm`
- **BCEWithLogitsLoss** for multi-label-ready training
- a **small sampled subset** of training data by default so the first run is fast and safe

This is intentionally conservative. It is built to be your first stable rung, not your final leaderboard model.

## What to improve next

1. use more data and better folds
2. add audio augmentation and class balancing
3. pseudo-label `train_soundscapes`
4. add stronger backbones like EfficientNetV2 / ConvNeXt / AST / PaSST-style models
5. introduce SED heads for temporal prediction
6. blend calibrated CNN + SED outputs

## Desktop-to-Kaggle strategy

For stronger models, train on your desktop GPU and keep Kaggle only for final inference:

- train large backbones offline
- save `checkpoint.pt`
- upload checkpoint as a Kaggle dataset or attach it to your Kaggle notebook
- keep Kaggle notebook focused on **loading weights + inference + submission** so it stays under the runtime limit

## Notes

- The default config intentionally limits the first baseline run.
- After the pipeline works, scale `train_subset_per_class`, `max_train_rows`, epochs, and backbone size.
- For Kaggle notebook runtime control, inference-only notebooks are usually much safer than full training notebooks once your models get stronger.
