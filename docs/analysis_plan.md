# Analysis plan

_Rebuilt 2026-12-04 from the evidence-based `docs/STATUS.md`. One analysis at a time: each gets
a spec here, is approved, run in Claude Code, logged with `/wrap-up`, then the next one is specified._

## Goal

Quantify how well, and where, frozen pretrained geospatial encoders transfer to unseen disaster
events and an unseen country for cropland-damage mapping, compared with a U-Net trained from
scratch under the same Siamese / change-fusion / decoder pipeline. Every claim is backed by
event-level statistics (event-macro IoU/F1, paired event bootstrap), reported per hazard.

## Scope (decided)

- Models: the 12 canonical runs in STATUS.md (TerraMind bandfix, CROMA bandfix, Prithvi tiny,
  Prithvi 100M, DOFA, U-Net; Flood and Burnt).
- Eval sets: `in_distribution` (test) and the OOD hold-out (Philippines / South Africa).
- Excluded: water-shortcut and dNBR baselines, AlphaEarth, pooled training, USA control
  (internal only), normalization question. Original-band TerraMind/CROMA runs: appendix ablation only.
- Legacy notebooks and `result_analysis/` are reference only; nothing is reused as code.

## Research questions

| RQ | Question | Paper output |
|---|---|---|
| RQ1 | How do frozen FM encoders compare with a from-scratch U-Net on unseen events, and which pairwise gaps are statistically real? | Main results table with paired-bootstrap differences |
| RQ2 | How large is the drop from unseen events to an unseen country, and does the model ranking hold? | Generalization-gap figure |
| RQ3 | Which event properties (severity, phenological stage, region, pre/post acquisition gap, damaged-area size) explain where models fail? | Failure-analysis figure |
| RQ4 | Do models fail on the same events (shared difficulty / label noise) or different ones (complementary representations)? | Agreement analysis + qualitative cases |
| RQ5 | Do predicted maps recover chip-level damaged fraction (severity), and what does each model cost? | Secondary results |
| App. | Effect of the S2 band-order fix on TerraMind and CROMA. | Appendix table |

## Design checklist (every analysis)

1. Claim and RQ in one sentence. 2. Empty table/figure sketch. 3. Inputs: runs (from
`analysis/config/runs.yaml`), eval set, metadata columns. 4. Definitions: unit = event, metric
formulas, empty-event handling, bootstrap settings. 5. Sanity check against an existing number.
6. Comparisons and strata fixed before looking at results.

## Analysis 1 — Results foundation

**Purpose.** One tidy per-chip table that every later analysis reads, so metrics are computed
once, the same way, without re-running models.

### Step 1 — Inspection (done 2026-12-04)

- Per evaluation `<run>/<eval>/`: `metrics.json` (macro, 95% CI, micro, per-event metrics;
  no counts, no chip ids), `metrics.txt` (per-chip metrics keyed by loader index),
  `geotiffs/predicted_map_{idx}_colored.tif` (hard class map; no logits), `eval_loader.yaml`.
- Classes: 0 = ignore, 1 = undamaged, 2 = damaged. Prediction is argmax; pixels whose label is
  ignore are forced to 0 (`Evaluator.py:195-202`). Counts use classes 1–2 on valid pixels
  (`utils.py:213-232`).
- Event IoU = IoU of counts summed over the event's chips; macro = unweighted mean over
  events; CI = 2,000-draw percentile event bootstrap, unseeded (`utils.py:252`).
- Raster index i = row i of `manifest.parquet` filtered to the split and `has_s1 == True`,
  in manifest order (verified: ignore masks agree 100%).
- Rasters are 672 × 672 (512 chip zero-padded, 9 tiles of 224, padding never removed) and
  written with the 512 px transform, so they are mis-georeferenced. Crop `[80:592, 80:592]`
  before any use. Metrics unaffected.
- Rebuilt counts reproduce every per-event IoU of all 12 canonical OOD evals exactly.
- Some models predict class 0 on a few valid pixels; these fall outside TP/FP/FN/TN in both
  `metrics.json` and `analysis/`.
  - Burnt: CROMA, Prithvi 100M and DOFA. On OOD that is 344, 1,077 and 474 of 10.9 M valid
    pixels.
  - Flood: TerraMind and DOFA on the test set (79 and 206); none on OOD.
  - At most ~1e-4 of valid pixels for any run (`analysis/reports/01_validation.md`).
  - Corrected 2026-12-04: step 1 checked OOD only and had said "Flood models: none".
- No logits saved, so threshold / PR / calibration analyses need a re-evaluation.

### Steps 2–6 — Build

2. **Run registry.** `analysis/config/runs.yaml`: the 12 canonical runs, plus the 4
   original-band TerraMind/CROMA runs with `appendix: true`. Fields: hazard, encoder, variant,
   run id, run folder (resolve the `_best` renames here), eval folders
   (`in_distribution`, OOD folder name), manifest path.
3. **Library + tests.** `analysis/lib/io.py`: index → chip_id via the filtered manifest;
   load prediction raster and crop `[80:592, 80:592]`; load label from shards; assert the
   ignore masks agree for every chip (fail loudly otherwise). `analysis/lib/metrics.py`:
   counts over classes 1–2 on valid pixels exactly as `utils.py`, plus a separate count of
   valid pixels predicted 0 (`n_pred_ignore`); IoU, F1, precision, recall from counts;
   event-pooled IoU/F1; event-macro and micro; seeded percentile event bootstrap
   (default 2,000 draws, seed 0); paired event bootstrap for model differences. Mirror
   `utils.py` for the edge case of an event with an empty union (no damaged label and no
   damaged prediction): read the code, document what it does, test it.
   Tests in `analysis/tests/` on a hand-computed toy case. **Checkpoint: stop for review
   of metrics.py and tests before step 4.**
4. **Build table.** `analysis/01_build_chip_results.py` → `analysis/data/chip_results.parquet`,
   one row per (run × eval set × chip): run fields from runs.yaml; chip_id, event_id;
   TP, FP, FN, TN, n_valid, n_pred_ignore; labelled and predicted damaged fraction; manifest
   metadata (country, continent/region, severity class, damage fraction, event and image dates,
   has_s1, any coordinates). CPU only; use `sbatch` if it runs more than ~10 minutes.
5. **Validation report** `analysis/reports/01_validation.md`, for every run × eval set:
   per-event IoU and macro IoU vs `metrics.json` (acceptance: max |diff| < 1e-6); micro IoU vs
   `metrics.json`; CI bounds vs `metrics.json` (expected to differ slightly, report the size);
   chip/event counts vs STATUS.md (Flood test 959/245, OOD 68/21; Burnt test 923/280, OOD
   71/22); total `n_pred_ignore` per run; share of chips with null country / region per hazard.
   Mismatches are reported and explained, never patched.
6. `analysis/README.md`: what each output is and the one command that regenerates it.

**Note.** Built on the existing October runs. When the canonical cells are re-run from
current code, change run ids in `runs.yaml` and regenerate.

## Code fixes to make before the canonical re-runs (separate branch, not analysis)

- Remove the padding / fix the GeoTIFF transform (`AgDamageShardDataset.py:445`, Evaluator).
- Save per-chip TP/FP/FN/TN keyed by chip_id in the eval output.
- Save per-chip damaged-class probabilities (e.g. float16 or quantized) to enable RQ5
  threshold / calibration analyses.
- Seed the evaluator's bootstrap.

## Later analyses (specified one at a time)

2. RQ1 headline table + paired bootstrap. 3. RQ2 generalization gap. 4. RQ3 failure
covariates (needs geography metadata). 5. RQ4 agreement + qualitative cases. 6. RQ5 severity
(from class maps now; thresholds/calibration only after re-runs that save probabilities) and cost. 7. Appendix bandfix ablation.