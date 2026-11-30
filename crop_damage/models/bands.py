from collections.abc import Sequence

import torch

# Channel layout of the AgDamage shards, verified against real chips: S2 is
# B2..B12 without B10, followed by an NDVI channel (no B1); S1 is VV, VH.
# Names follow terratorch's band naming.
AGDAMAGE_BAND_LAYOUT = {
    "S2L2A": (
        "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3",
        "NIR_BROAD", "NIR_NARROW", "WATER_VAPOR", "SWIR_1", "SWIR_2", "NDVI",
    ),
    "S1GRD": ("VV", "VH"),
}


def select_bands(image: torch.Tensor, modality: str, band_names: Sequence[str]) -> torch.Tensor:
    """
    Reorder a (B, C, H, W) shard tensor into `band_names` order. Bands the
    shards don't carry (e.g. COASTAL_AEROSOL / B1) are zero-filled, as PANGAEA
    does for bands missing from a dataset.
    """
    layout = AGDAMAGE_BAND_LAYOUT[modality]
    if image.ndim != 4 or image.shape[1] != len(layout):
        raise ValueError(
            f"Expected '{modality}' as BCHW with {len(layout)} channels, got shape {tuple(image.shape)}."
        )
    zeros = None
    channels = []
    for name in band_names:
        if name in layout:
            index = layout.index(name)
            channels.append(image[:, index : index + 1])
        else:
            if zeros is None:
                zeros = image.new_zeros(image.shape[0], 1, image.shape[2], image.shape[3])
            channels.append(zeros)
    return torch.cat(channels, dim=1)
