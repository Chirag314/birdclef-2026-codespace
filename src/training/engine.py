from __future__ import annotations

from dataclasses import dataclass

import torch
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm


@dataclass
class EpochResult:
    loss: float
    auc: float | None


def run_train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0.0
    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is None:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        else:
            with torch.autocast(device_type=device.type, enabled=True):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * x.size(0)
    return total_loss / max(1, len(loader.dataset))


@torch.no_grad()
def run_valid_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    preds = []
    targets = []
    for x, y in tqdm(loader, desc="valid", leave=False):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        preds.append(torch.sigmoid(logits).cpu())
        targets.append(y.cpu())
    preds = torch.cat(preds).numpy()
    targets = torch.cat(targets).numpy()
    auc = None
    try:
        auc = roc_auc_score(targets, preds, average="macro")
    except ValueError:
        pass
    return EpochResult(loss=total_loss / max(1, len(loader.dataset)), auc=auc)
