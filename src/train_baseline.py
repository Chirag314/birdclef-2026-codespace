from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.data.dataset import BirdTrainDataset
from src.data.io import load_train_metadata
from src.models.cnn import BirdCLEFCNN
from src.training.engine import run_train_epoch, run_valid_epoch
from src.utils.config import load_config
from src.utils.repro import seed_everything


def build_subset(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    parts = []
    per_class = int(cfg.get("train_subset_per_class", 50))
    for _, g in df.groupby("primary_label"):
        parts.append(g.sample(n=min(len(g), per_class), random_state=cfg["seed"]))
    out = pd.concat(parts, ignore_index=True)
    max_rows = int(cfg.get("max_train_rows", len(out)))
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=cfg["seed"]).reset_index(drop=True)
    return out.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    model_dir = Path(cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_train_metadata(args.data_dir)
    df = build_subset(df, cfg)
    classes = sorted(df["primary_label"].unique().tolist())
    label_to_idx = {label: i for i, label in enumerate(classes)}

    train_df, valid_df = train_test_split(
        df,
        test_size=0.15,
        random_state=cfg["seed"],
        stratify=df["primary_label"],
    )

    train_ds = BirdTrainDataset(train_df, args.data_dir, label_to_idx, cfg)
    valid_ds = BirdTrainDataset(valid_df, args.data_dir, label_to_idx, cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"])
    valid_loader = DataLoader(valid_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BirdCLEFCNN(cfg["backbone"], len(classes)).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() and cfg.get("mixed_precision", True) else None

    best_auc = -1.0
    history = []
    for epoch in range(cfg["epochs"]):
        train_loss = run_train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        valid_result = run_valid_epoch(model, valid_loader, criterion, device)
        auc_display = valid_result.auc if valid_result.auc is not None else float("nan")
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "valid_loss": valid_result.loss, "valid_auc": auc_display})
        print(f"epoch={epoch + 1} train_loss={train_loss:.4f} valid_loss={valid_result.loss:.4f} valid_auc={auc_display:.5f}")
        current_auc = valid_result.auc if valid_result.auc is not None else -1.0
        if current_auc > best_auc:
            best_auc = current_auc
            torch.save({"model": model.state_dict(), "classes": classes, "config": cfg}, model_dir / "baseline_best.pt")

    pd.DataFrame(history).to_csv(model_dir / "history.csv", index=False)
    print(f"saved model to {model_dir / 'baseline_best.pt'}")


if __name__ == "__main__":
    main()
