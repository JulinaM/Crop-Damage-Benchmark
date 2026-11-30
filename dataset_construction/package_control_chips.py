"""
Package the Sen1Floods11 USA cropland chips (damage_mapping_terramind V2) in
AgDamage's shard format, so the existing Evaluator can score trained models on
them unchanged. Each chip is its own "event" (they all come from one flood, so
event-level grouping would leave a single group to average over).

    python3 dataset_construction/package_control_chips.py

Conversions, all needed to match what AgDamageShardDataset expects:
- S2 After is the 13-band Sen1Floods11 product (B1..B12 with B8A and B10): B1
  and B10 are dropped and NDVI is appended as (B8A-B4)/(B8A+B4), the shards'
  definition. S2 Before already has the 12-band layout. After stays top-of-
  atmosphere while Before is surface reflectance; that difference can't be
  undone here and is a domain shift for models that use S2.
- Labels are 0 ignore / 1 non-flooded / 2 flooded crop. They are rewritten to
  AgDamage's raw coding (1 flooded, 2 non-flooded, 3 ignore) so that the
  loaders' usual class_remap applies.
"""
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile

SOURCE = Path("/users/PGS0218/julina/projects/geography/damage_mapping_terramind/V2/data/input/flood_data")
OUTPUT = Path(__file__).resolve().parents[1] / "data/input/control_usa/Control"
AFTER_KEEP = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12")


def to_bytes(array: np.ndarray, reference, dtype: str, nodata) -> bytes:
    profile = {
        "driver": "GTiff", "height": array.shape[1], "width": array.shape[2], "count": array.shape[0],
        "dtype": dtype, "crs": reference.crs, "transform": reference.transform, "nodata": nodata,
    }
    with MemoryFile() as mf:
        with mf.open(**profile) as dst:
            dst.write(array.astype(dtype))
        return mf.read()


def add_member(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def s2_after_to_shard_layout(src) -> np.ndarray:
    bands = {name: src.read(index + 1).astype("float32") for index, name in enumerate(src.descriptions)}
    bands = {name: np.where(band == 0, np.nan, band) for name, band in bands.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (bands["B8A"] - bands["B4"]) / (bands["B8A"] + bands["B4"])
    return np.nan_to_num(np.stack([bands[name] for name in AFTER_KEEP] + [ndvi]), nan=0.0)


def main() -> None:
    (OUTPUT / "shards/test").mkdir(parents=True, exist_ok=True)
    rows = []
    with tarfile.open(OUTPUT / "shards/test/test-000000.tar", "w") as tar:
        for split in ("Train", "Validation", "Test"):
            for label_path in sorted((SOURCE / split / "Labels").glob("LabelMask_USA_*.tif")):
                chip = label_path.stem.split("_")[-1]
                chip_id = f"USA_{chip}"
                with rasterio.open(label_path) as src:
                    label = src.read(1)
                    raw = np.full(label.shape, 3, dtype="uint8")
                    raw[label == 1], raw[label == 2] = 2, 1
                    add_member(tar, f"{chip_id}.label.tif", to_bytes(raw[None], src, "uint8", 255))
                    reference = src
                for key, folder, name in (("s1_pre", "Before/S1GRD", "S1Before"), ("s1_post", "After/S1GRD", "S1After")):
                    with rasterio.open(SOURCE / split / folder / f"{name}_USA_{chip}.tif") as src:
                        assert src.shape == label.shape, (chip, key, src.shape)
                        add_member(tar, f"{chip_id}.{key}.tif", to_bytes(np.nan_to_num(src.read(), nan=0.0), reference, "float32", 0.0))
                with rasterio.open(SOURCE / split / "Before/S2L2A" / f"S2Before_USA_{chip}.tif") as src:
                    assert src.shape == label.shape and src.descriptions[-1] == "NDVI", chip
                    add_member(tar, f"{chip_id}.s2_pre.tif", to_bytes(np.nan_to_num(src.read(), nan=0.0), reference, "float32", 0.0))
                with rasterio.open(SOURCE / split / "After/S2L2A" / f"S2After_USA_{chip}.tif") as src:
                    assert src.shape == label.shape and src.count == 13, chip
                    add_member(tar, f"{chip_id}.s2_post.tif", to_bytes(s2_after_to_shard_layout(src), reference, "float32", 0.0))
                rows.append({"chip_id": chip_id, "event_id": chip_id, "split": "test", "shard": "test-000000.tar",
                             "has_s1": True, "event_date_start": "2019-01-01", "source_split": split})
    manifest = pd.DataFrame(rows)
    manifest.to_parquet(OUTPUT / "manifest.parquet")
    print(f"{len(manifest)} chips -> {OUTPUT}")


if __name__ == "__main__":
    main()
