from collections.abc import Mapping
from typing import Sequence

import torch
import torch.nn as nn
from terratorch.registry import BACKBONE_REGISTRY

from crop_damage.models.bands import AGDAMAGE_BAND_LAYOUT


class DofaEncoder(nn.Module):
    """
    Thin wrapper around a DOFA backbone registered in Terratorch.

    DOFA builds its patch-embedding weights from each channel's wavelength, so
    bands are selected by name: every entry of `model_bands` is looked up in
    the shard channel layout (crop_damage/models/bands.py) and stacked, in that order, into a
    single image (optical + SAR in one forward pass, as PANGAEA does for DOFA).
    Terratorch maps VV/VH to 5.405, the value used in DOFA's own Sentinel-1
    example.
    """

    MODALITY_LAYOUT = AGDAMAGE_BAND_LAYOUT
    DEFAULT_MODEL_BANDS = MODALITY_LAYOUT["S2L2A"][:-1] + MODALITY_LAYOUT["S1GRD"]

    def __init__(
        self,
        version: str,
        pretrained: bool = True,
        finetune: bool = False,
        modalities: Sequence[str] = ("S2L2A", "S1GRD"),
        num_layers: int = 12,
        **build_kwargs,
    ) -> None:
        super().__init__()
        self.version = version
        self.pretrained = pretrained
        self.finetune = finetune
        self.modalities = tuple(modalities)
        self.build_kwargs = dict(build_kwargs)
        self.model_bands = tuple(self.build_kwargs.pop("model_bands", None) or self.DEFAULT_MODEL_BANDS)
        self.band_sources = [self._locate_band(band) for band in self.model_bands]

        # Terratorch's DOFA wrapper returns only the last block unless asked;
        # return every block so encoder.feature_indices selects levels the
        # same way it does for TerraMind/Prithvi.
        self.model = BACKBONE_REGISTRY.build(
            version,
            pretrained=pretrained,
            model_bands=list(self.model_bands),
            out_indices=list(range(num_layers)),
            **self.build_kwargs,
        )

        if not self.finetune:
            for param in self.model.parameters():
                param.requires_grad = False

    def forward(self, x):
        if isinstance(x, Mapping):
            x = self._prepare_input_tensor(x)
        return list(self.model(x))

    @property
    def decoder_spec(self) -> dict[str, object]:
        return {
            "input_adapter": "tokens",
            "token_dim": int(getattr(self, "token_dim", 768)),
            "feature_indices": list(getattr(self, "feature_indices", (3, 5, 7, 9, 11))),
            "remove_cls_token": True,
        }

    def _locate_band(self, band: str) -> tuple[str, int]:
        for modality in self.modalities:
            layout = self.MODALITY_LAYOUT.get(modality, ())
            if band in layout:
                return modality, layout.index(band)
        raise ValueError(
            f"DofaEncoder band '{band}' not found in the channel layout of modalities {self.modalities}."
        )

    def _prepare_input_tensor(self, x: Mapping[str, torch.Tensor]) -> torch.Tensor:
        for modality in {source for source, _ in self.band_sources}:
            if modality not in x:
                raise KeyError(f"DofaEncoder requires modality '{modality}' in the input.")
            expected = len(self.MODALITY_LAYOUT[modality])
            if x[modality].ndim != 4 or x[modality].shape[1] != expected:
                raise ValueError(
                    f"DofaEncoder expected '{modality}' as BCHW with {expected} channels, "
                    f"got shape {tuple(x[modality].shape)}."
                )
        channels = [x[modality][:, index : index + 1] for modality, index in self.band_sources]
        return torch.cat(channels, dim=1)
