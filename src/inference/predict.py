from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.data.audio import build_melspectrogram, load_audio, split_into_windows


@torch.no_grad()
def predict_soundscapes(model, sample_submission: pd.DataFrame, test_dir: str | Path, classes: list[str], cfg: dict, device) -> pd.DataFrame:
    test_dir = Path(test_dir)
    file_cache: dict[str, np.ndarray] = {}
    outputs = []

    for _, row in tqdm(sample_submission.iterrows(), total=len(sample_submission), desc="predict"):
        row_id = row["row_id"]
        soundscape_name = row_id.rsplit("_", 1)[0]
        if soundscape_name not in file_cache:
            file_cache[soundscape_name] = load_audio(test_dir / f"{soundscape_name}.ogg", cfg["sample_rate"])
        audio = file_cache[soundscape_name]
        windows = split_into_windows(audio, cfg["sample_rate"], cfg["clip_seconds"])
        probs = []
        for window in windows:
            x = build_melspectrogram(
                audio=window,
                sample_rate=cfg["sample_rate"],
                n_fft=cfg["n_fft"],
                hop_length=cfg["hop_length"],
                n_mels=cfg["n_mels"],
                fmin=cfg["fmin"],
                fmax=cfg["fmax"],
            ).unsqueeze(0).to(device)
            p = torch.sigmoid(model(x)).cpu().numpy()[0]
            probs.append(p)
        mean_prob = np.mean(probs, axis=0)
        outputs.append([row_id, *mean_prob.tolist()])

    return pd.DataFrame(outputs, columns=["row_id", *classes])
