from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class AlphaEarthEncoder(nn.Module):
    """
    Frozen AlphaEarth Foundations "encoder".

    AlphaEarth weights are not public; Google releases only its annual 64-dim
    embeddings at 10 m (Earth Engine GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL),
    fetched per chip by dataset_construction/fetch_alphaearth.py and loaded
    by AgDamageShardDataset as the "AlphaEarth" modality. The encoder output
    is therefore the input itself.

    The shared UNet2D decoder needs a multi-scale pyramid, but AlphaEarth gives
    a single full-resolution map. The pyramid is built by average pooling the
    embedding map by 2x per level, with no trainable parameters, so the
    trainable part (change fusion + decoder) matches the TerraMind setup. The
    decoder still sees less than with TerraMind: one 64-channel layer rather
    than five 768-channel transformer blocks.
    """

    def __init__(
        self,
        modalities: Sequence[str] = ("AlphaEarth",),
        embedding_dim: int = 64,
        num_levels: int = 5,
        **_,
    ) -> None:
        super().__init__()
        if list(modalities) != ["AlphaEarth"]:
            raise ValueError(f"AlphaEarthEncoder only takes the 'AlphaEarth' modality, got {list(modalities)}.")
        self.modalities = tuple(modalities)
        self.embedding_dim = int(embedding_dim)
        self.num_levels = int(num_levels)

    @property
    def decoder_spec(self) -> dict[str, object]:
        return {
            "input_adapter": "feature_maps",
            "feature_channels": [self.embedding_dim] * self.num_levels,
        }

    def forward(self, x: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        current = x["AlphaEarth"]
        features = [current]
        for _ in range(self.num_levels - 1):
            current = F.avg_pool2d(current, kernel_size=2, stride=2)
            features.append(current)
        return features
