from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data.io import load_sample_submission
from src.inference.predict import predict_soundscapes
from src.models.cnn import BirdCLEFCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.model_path, map_location="cpu")
    cfg = checkpoint["config"]
    classes = checkpoint["classes"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BirdCLEFCNN(cfg["backbone"], len(classes)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    sample_submission = load_sample_submission(args.data_dir)
    pred_df = predict_soundscapes(
        model=model,
        sample_submission=sample_submission,
        test_dir=Path(args.data_dir) / "test_soundscapes",
        classes=classes,
        cfg=cfg,
        device=device,
    )

    for col in sample_submission.columns:
        if col not in pred_df.columns:
            pred_df[col] = 0.0
    pred_df = pred_df[sample_submission.columns]

    out_dir = Path(cfg["submission_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "submission.csv"
    pred_df.to_csv(out_path, index=False)
    print(f"saved submission to {out_path}")


if __name__ == "__main__":
    main()
