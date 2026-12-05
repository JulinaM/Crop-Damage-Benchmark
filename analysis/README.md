# analysis/

Results analysis for the CropDamage benchmark paper. Every number here is computed by a numbered
script from saved artifacts (prediction GeoTIFFs, shard labels and sidecars, manifests,
`metrics.json`); no model is re-run. The specification of each analysis is in
`docs/analysis_plan.md`, and the current experiment state is in `docs/STATUS.md`.

All commands run from the repository root in the `lora` environment
(`module load miniconda3/24.1.2-py310 && source activate lora`).

## Layout

```
analysis/
  config/runs.yaml          run registry: the 12 canonical runs + 4 original-band appendix runs
  lib/io.py                 loading: run registry, manifest -> raster index, prediction crop, labels, sidecars
  lib/metrics.py            pixel counts, scores, event pooling, macro/micro, bootstraps (mirrors utils.py)
  tests/                    unittest suite for lib/
  01_build_chip_results.py  step 4: builds data/chip_results.parquet
  02_validate_chip_results.py  step 5: builds reports/01_validation.md and tables/01_validation.csv
  slurm/                    sbatch wrappers for scripts that run longer than ~10 minutes
  data/                     generated tables read by later analyses
  tables/, reports/, figures/  generated outputs
```

## Outputs and the command that regenerates each

| Output | What it is | Command |
|---|---|---|
| `data/chip_results.parquet` | One row per run × eval set × chip (16 runs; eval sets `test` and `ood`; 16,168 rows). Holds pixel counts, damaged fractions, and manifest and sidecar metadata. The base table for every later analysis. | `sbatch analysis/slurm/01_build_chip_results.slurm` (CPU, ~20 min). Interactive equivalent: `python analysis/01_build_chip_results.py`. |
| `reports/01_validation.md` | Checks the table against each run's `metrics.json` and the counts in `docs/STATUS.md`. Also gives empty-union event counts, macro IoU under both empty-event policies, and null geography metadata. | `python analysis/02_validate_chip_results.py` |
| `tables/01_validation.csv` | The same checks as a table, one row per run × eval set. | `python analysis/02_validate_chip_results.py` |
| test suite | Unit tests for `lib/`, plus a real-data check against `metrics.json` that is skipped when the data is not reachable. | `python -m unittest discover -s analysis/tests -t . -v` |

## Columns of `data/chip_results.parquet`

| Group | Columns | Notes |
|---|---|---|
| Run fields | `run_key`, `hazard`, `encoder`, `variant`, `run_id`, `appendix` | From `config/runs.yaml`. |
| Eval and chip | `eval_set`, `split`, `idx`, `chip_id`, `event_id` | `eval_set` is `test` or `ood`. `idx` is the prediction raster index. |
| Pixel counts | `TP`, `FP`, `FN`, `TN`, `n_valid`, `n_pred_ignore` | Damaged = positive. `n_valid` counts pixels whose label is not ignore. `n_pred_ignore` counts valid pixels predicted ignore. |
| Damaged pixels | `label_damaged_px`, `pred_damaged_px`, `label_damaged_frac`, `pred_damaged_frac` | The fractions are over `n_valid`, i.e. non-excluded cropland. The manifest's `damaged_crop_frac` uses a different denominator. |
| Manifest | `continent`, `country`, `place`, `geo_bucket`, `event_date_start`, `event_date_end`, `cropland_frac`, `excluded_crop_frac`, `damaged_crop_frac`, `damaged_crop_px`, `hazard_severity_mean`, `severity_mean`, `severity_ivw`, `severity_class`, `phenology_stage`, `qc_verdict`, `min_lon`, `min_lat`, `max_lon`, `max_lat`, `rank`, `source`, `tier`, `crs`, `shard`, `has_s1`, `subset` | Hazard-specific columns are renamed to common names: `flooded_crop_*` / `burned_crop_*` become `damaged_crop_*`, and `flood_persistence_mean` (0–100) / `burn_severity_mean` (0–4) become `hazard_severity_mean`. |
| Sidecar | `hazard_date`, `stage_at_event`, `stage_agreement`, `phenology_n_valid_pixels`, `growth_cycle`, `s2_pre_date`, `s2_post_date`, `s1_pre_date`, `s1_post_date`, `s2_pre_clear_frac`, `s2_post_clear_frac`, `s1_pass`, `s1_rel_orbit`, `qc_s1_usable`, `qc_s2_usable`, `qc_n_usable_rasters`, `provenance_n_independent`, `provenance_confirmed_by` | From each chip's `<chip_id>.json`. |

## Conventions

- **Metrics** mirror `crop_damage/models/utils.py` exactly, including where `eps` is placed.
  Event metrics pool counts over the event's chips first. The macro is the unweighted mean over
  events. Micro scores the counts summed over all chips.
- **Empty-union events** (no damaged pixel in the label and none predicted) are controlled by
  `empty_policy`:
  - `legacy_zero` (the default) scores them 0 and keeps them, which matches `utils.py` and
    `metrics.json`;
  - `exclude` drops them from event-level means and bootstraps.

  In paired comparisons, `exclude` drops an event that is empty for either model.
- **Bootstraps** are percentile event bootstraps with 2,000 draws and seed 0.
- **Prediction rasters** are 672 × 672 and mis-georeferenced (padding never removed).
  `lib/io.load_prediction` crops them to `[80:592, 80:592]` and fails if the padding is not zero.
- **Re-runs.** When the canonical cells are re-run from current code, change `run_id` and
  `run_dir` in `config/runs.yaml` and rerun the commands above.
