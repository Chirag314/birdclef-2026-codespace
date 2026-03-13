from __future__ import annotations

import timm
import torch
from torch import nn
import torch.nn.functional as F


class BirdCLEFCNN(nn.Module):
    def __init__(self, backbone: str, n_classes: int, in_chans: int = 1):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=True,
            in_chans=in_chans,
            num_classes=0,
            global_pool="",
        )
        feat_dim = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        if feat.ndim == 3:
            feat = feat.unsqueeze(-1)
        feat = self.pool(feat).flatten(1)
        return self.head(F.dropout(feat, p=0.2, training=self.training))
