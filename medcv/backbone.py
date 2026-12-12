"""Frozen ImageNet backbone used as a feature extractor (MobileNetV3-Small, 576-d)."""
from __future__ import annotations

import numpy as np
import torch
import torchvision


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        self.features = m.features
        self.pool = m.avgpool
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)


def embed(model: Backbone, batch: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(batch)).numpy()
