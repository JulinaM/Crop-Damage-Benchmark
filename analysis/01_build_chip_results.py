"""Analysis 1, step 4: build analysis/data/chip_results.parquet.

One row per (run x eval set x chip) for every run in analysis/config/runs.yaml (canonical and
appendix) and eval sets `test` and `ood`. Each row holds:
- run fields from runs.yaml;
- chip_id, event_id, raster index;
- pixel counts TP, FP, FN, TN, n_valid, n_pred_ignore (analysis/lib/metrics.py);
- labelled and predicted damaged pixels and fractions (over valid pixels);
- manifest metadata, with hazard-specific columns renamed to common names;
- sidecar metadata (image dates, phenology, QC, provenance).

Only saved artifacts are read (prediction GeoTIFFs, shard labels and sidecars, manifests); no
model is run. Each chip's label and sidecar are read once and scored against every run.

    python analysis/01_build_chip_results.py [--limit N]     # from the repo root, env `lora`
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.lib import io as A  # noqa: E402
from analysis.lib import metrics as M  # noqa: E402

OUT = Path(__file__).resolve().parent / "data" / "chip_results.parquet"
EVAL_SETS = ("test", "ood")

# hazard-specific manifest columns -> common names
RENAME = {
    "flooded_crop_frac": "damaged_crop_frac", "burned_crop_frac": "damaged_crop_frac",
    "flooded_crop_px": "damaged_crop_px", "burned_crop_px": "damaged_crop_px",
    "flood_persistence_mean": "hazard_severity_mean", "burn_severity_mean": "hazard_severity_mean",
}
MANIFEST_COLS = [
    "rank", "source", "tier", "continent", "country", "place", "geo_bucket",
    "event_date_start", "event_date_end", "crs", "cropland_frac", "excluded_crop_frac",
    "damaged_crop_frac", "damaged_crop_px", "hazard_severity_mean",
    "severity_mean", "severity_ivw", "severity_class", "phenology_stage", "qc_verdict",
    "min_lon", "min_lat", "max_lon", "max_lat", "shard", "has_s1", "subset",
]
DATE_COLS = ["event_date_start", "event_date_end", "hazard_date",
             "s2_pre_date", "s2_post_date", "s1_pre_date", "s1_post_date"]


def build_eval(reg: dict, hazard: str, eval_set: str, runs: list[dict], limit: int | None) -> list[dict]:
    infos = {r["key"]: A.eval_info(reg, r, eval_set) for r in runs}
    ref = next(iter(infos.values()))
    for key, info in infos.items():  # all runs of a hazard must use the same eval data
        for f in ("split", "data_root", "label_band", "class_remap"):
            if info[f] != ref[f]:
                raise ValueError(f"{key} {eval_set}: {f} {info[f]!r} differs from {ref[f]!r}")
    split, data_root = ref["split"], ref["data_root"]
    chips = A.loader_chips(runs[0]["manifest"], split).rename(columns=RENAME)
    for key, info in infos.items():
        n = len(list((info["folder"] / "geotiffs").glob("predicted_map_*_colored.tif")))
        if n != len(chips):
            raise AssertionError(f"{key} {eval_set}: {n} GeoTIFFs but {len(chips)} loader chips")
    if limit:
        chips = chips.iloc[:limit]

    rows = []
    for idx, row in chips.iterrows():
        label = A.load_label(data_root, hazard, split, row, ref["label_band"], ref["class_remap"])
        meta = {c: row[c] for c in MANIFEST_COLS if c in row.index}
        meta.update(A.sidecar_fields(A.load_sidecar(data_root, hazard, split, row)))
        label_dmg = int((label == M.POS).sum())
        for run in runs:
            pred = A.load_prediction(A.prediction_path(infos[run["key"]]["folder"], idx))
            A.check_ignore_agreement(pred, label, row["chip_id"])
            c = M.confusion_counts(pred, label)
            pred_dmg = int(((pred == M.POS) & (label != M.IGNORE)).sum())
            nv = c["n_valid"]
            rows.append({
                "run_key": run["key"], "hazard": hazard, "encoder": run["encoder"],
                "variant": run["variant"], "run_id": run["run_id"], "appendix": bool(run["appendix"]),
                "eval_set": eval_set, "split": split, "idx": int(idx),
                "chip_id": row["chip_id"], "event_id": row["event_id"],
                **c,
                "label_damaged_px": label_dmg, "pred_damaged_px": pred_dmg,
                "label_damaged_frac": label_dmg / nv if nv else np.nan,
                "pred_damaged_frac": pred_dmg / nv if nv else np.nan,
                **meta,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="first N chips per eval set (debug)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    reg = A.load_registry()
    rows = []
    for hazard in ("Flooded", "Burnt"):
        runs = [r for r in reg["runs"] if r["hazard"] == hazard]
        for eval_set in EVAL_SETS:
            t0 = time.time()
            part = build_eval(reg, hazard, eval_set, runs, args.limit)
            rows += part
            print(f"{hazard:8s} {eval_set:4s}: {len(part):6d} rows from {len(runs)} runs "
                  f"in {time.time() - t0:6.1f} s", flush=True)

    df = pd.DataFrame(rows)
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ("run_key", "hazard", "encoder", "variant", "run_id", "eval_set", "split"):
        df[c] = df[c].astype("category")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
