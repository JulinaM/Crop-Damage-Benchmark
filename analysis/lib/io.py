"""Loading saved evaluation artifacts for analysis/ (no model re-runs).

Facts from Analysis 1, step 1 (docs/analysis_plan.md):
- Raster index i = row i of manifest.parquet filtered to the eval split and has_s1 == True,
  in manifest order (as AgDamageShardDataset._build_index).
- Prediction rasters are 672 x 672: the 512 px chip zero-padded by 80 px on each side and never
  cropped, written with the unpadded transform. They must be cropped to [80:592, 80:592].
- Labels come from <chip_id>.label.tif in the chip's shard tar, band `label_band`, remapped with
  `class_remap`; unmapped values (including nodata 255) stay ignore (as _read_label).
- The Evaluator forces predictions to 0 wherever the label is ignore (Evaluator.py:195-202).
"""
from __future__ import annotations

import json
import tarfile
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.io import MemoryFile

CHIP, PAD, RASTER = 512, 80, 672
REGISTRY = Path(__file__).resolve().parents[1] / "config" / "runs.yaml"


# ---------------------------------------------------------------- registry

def load_registry(path: str | Path | None = None) -> dict:
    """Read runs.yaml; resolve each run's run_dir to an absolute Path (must exist)."""
    reg = yaml.safe_load(Path(path or REGISTRY).read_text())
    root = Path(reg["repo_root"])
    for run in reg["runs"]:
        run_dir = root / run["run_dir"]
        if not run_dir.is_dir():
            raise FileNotFoundError(f"run {run['key']}: run_dir not found: {run_dir}")
        run["run_dir"] = run_dir
        run["manifest"] = Path(reg["manifests"][run["hazard"]])
    return reg


def eval_info(reg: dict, run: dict, eval_set: str) -> dict:
    """Eval folder and loader settings for (run, eval_set in {'test', 'ood'}), read from the
    eval's own eval_loader.yaml and cross-checked against the registry."""
    spec = reg["evals"][run["hazard"]][eval_set]
    folder = run["run_dir"] / spec["folder"]
    loader = yaml.safe_load((folder / "eval_loader.yaml").read_text())
    if loader["split"] != spec["split"]:
        raise ValueError(f"{folder}: eval_loader split {loader['split']!r} != registry {spec['split']!r}")
    if list(loader["hazards"]) != [run["hazard"]]:
        raise ValueError(f"{folder}: eval_loader hazards {loader['hazards']} != [{run['hazard']!r}]")
    return {
        "folder": folder,
        "split": loader["split"],
        "data_root": Path(loader["data_root"]),
        "label_band": int(loader["label_band"]),
        "class_remap": {int(k): int(v) for k, v in loader["class_remap"].items()},
        "metrics": json.loads((folder / "metrics.json").read_text()),
    }


# ---------------------------------------------------------------- chips, predictions, labels

def loader_chips(manifest_path: str | Path, split: str, require_s1: bool = True) -> pd.DataFrame:
    """Manifest rows in loader order: split filter, then has_s1 filter, original order kept,
    re-indexed from 0 so that row i <-> predicted_map_{i}_colored.tif."""
    m = pd.read_parquet(manifest_path)
    m = m[m["split"] == split]
    if require_s1 and "has_s1" in m.columns:
        m = m[m["has_s1"].astype(bool)]
    return m.reset_index(drop=True)


def prediction_path(eval_folder: Path, idx: int) -> Path:
    return Path(eval_folder) / "geotiffs" / f"predicted_map_{idx}_colored.tif"


def load_prediction(path: str | Path) -> np.ndarray:
    """Read a prediction raster, check shape and the all-zero padding ring, return the 512 chip."""
    with rasterio.open(path) as src:
        arr = src.read(1)
    if arr.shape != (RASTER, RASTER):
        raise ValueError(f"{path}: expected {RASTER}x{RASTER}, got {arr.shape}")
    ring = arr.copy()
    ring[PAD:PAD + CHIP, PAD:PAD + CHIP] = 0
    if ring.any():
        raise ValueError(f"{path}: {int((ring != 0).sum())} non-zero pixels in the padding ring")
    return arr[PAD:PAD + CHIP, PAD:PAD + CHIP].astype(np.uint8)


@lru_cache(maxsize=8)
def _open_tar(shard_path: str) -> tarfile.TarFile:
    return tarfile.open(shard_path)


def remap_label(band: np.ndarray, class_remap: dict[int, int], ignore_index: int = 0) -> np.ndarray:
    """As AgDamageShardDataset._read_label: start at ignore, apply remap; unmapped stay ignore."""
    y = np.full(band.shape, ignore_index, dtype=np.uint8)
    for raw, mapped in class_remap.items():
        y[band == raw] = mapped
    return y


def load_label(data_root: str | Path, hazard: str, split: str, row: pd.Series, label_band: int,
               class_remap: dict[int, int], ignore_index: int = 0) -> np.ndarray:
    """Remapped label of one chip, read from its shard tar."""
    shard = Path(data_root) / hazard / "shards" / split / row["shard"]
    tar = _open_tar(str(shard))
    raw = tar.extractfile(f"{row['chip_id']}.label.tif").read()
    with MemoryFile(raw) as mf, mf.open() as src:
        band = src.read(label_band)
    return remap_label(band, class_remap, ignore_index)


def load_sidecar(data_root: str | Path, hazard: str, split: str, row: pd.Series) -> dict:
    """The chip's <chip_id>.json sidecar from its shard tar."""
    shard = Path(data_root) / hazard / "shards" / split / row["shard"]
    return json.loads(_open_tar(str(shard)).extractfile(f"{row['chip_id']}.json").read())


def sidecar_fields(sidecar: dict) -> dict:
    """Flat per-chip metadata from a sidecar that the manifest lacks: image dates and clear
    fractions, S1 geometry, phenology at the event (flood_date / burn_date and stage), QC
    usability flags, provenance. Missing keys give None."""
    img = sidecar.get("imagery") or {}
    phen = sidecar.get("phenology") or {}
    qc = sidecar.get("qc") or {}
    prov = sidecar.get("provenance") or {}
    get = lambda d, k: (d.get(k) if isinstance(d, dict) else None)
    confirmed = prov.get("confirmed_by")
    return {
        "hazard_date": phen.get("flood_date", phen.get("burn_date")),
        "stage_at_event": phen.get("stage_at_flood", phen.get("stage_at_burn")),
        "stage_agreement": phen.get("stage_agreement"),
        "phenology_n_valid_pixels": phen.get("n_valid_pixels"),
        "growth_cycle": phen.get("growth_cycle"),
        "s2_pre_date": get(img.get("s2_pre"), "date"),
        "s2_post_date": get(img.get("s2_post"), "date"),
        "s1_pre_date": get(img.get("s1_pre"), "date"),
        "s1_post_date": get(img.get("s1_post"), "date"),
        "s2_pre_clear_frac": get(img.get("s2_pre"), "clear_frac"),
        "s2_post_clear_frac": get(img.get("s2_post"), "clear_frac"),
        "s1_pass": get(img.get("s1_post"), "pass"),
        "s1_rel_orbit": get(img.get("s1_post"), "rel_orbit"),
        "qc_s1_usable": qc.get("s1_usable"),
        "qc_s2_usable": qc.get("s2_usable"),
        "qc_n_usable_rasters": qc.get("n_usable_rasters"),
        "provenance_n_independent": prov.get("n_independent"),
        "provenance_confirmed_by": ";".join(confirmed) if isinstance(confirmed, list) else confirmed,
    }


def check_ignore_agreement(pred: np.ndarray, label: np.ndarray, chip_id: str) -> None:
    """Fail loudly unless every label-ignore pixel is predicted 0 (the Evaluator's invariant;
    a mismatch means wrong chip mapping or crop). Valid pixels predicted 0 are allowed here and
    counted as n_pred_ignore by metrics.confusion_counts."""
    if pred.shape != label.shape:
        raise ValueError(f"{chip_id}: pred {pred.shape} vs label {label.shape}")
    bad = int(((label == 0) & (pred != 0)).sum())
    if bad:
        raise AssertionError(f"{chip_id}: {bad} label-ignore pixels have a non-zero prediction "
                             "(chip mapping or crop is wrong)")


def iter_eval_chips(reg: dict, run: dict, eval_set: str) -> Iterator[tuple[int, pd.Series, np.ndarray, np.ndarray]]:
    """Yield (idx, manifest row, cropped prediction, label) for every chip of one evaluation,
    with all checks applied."""
    info = eval_info(reg, run, eval_set)
    chips = loader_chips(run["manifest"], info["split"])
    n_tifs = len(list((info["folder"] / "geotiffs").glob("predicted_map_*_colored.tif")))
    if n_tifs != len(chips):
        raise AssertionError(f"{info['folder']}: {n_tifs} GeoTIFFs but {len(chips)} loader chips")
    for idx, row in chips.iterrows():
        pred = load_prediction(prediction_path(info["folder"], idx))
        label = load_label(info["data_root"], run["hazard"], info["split"], row,
                           info["label_band"], info["class_remap"])
        check_ignore_agreement(pred, label, row["chip_id"])
        yield idx, row, pred, label
