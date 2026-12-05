# Log

Dated history, newest first. Append only. Current state lives in `docs/STATUS.md`.

## 2026-12-04 (later) — STATUS re-verified; Analysis 1 results foundation built

`/rebuild-status` was run again from evidence. It corrected the earlier entry: the Oct 5–6 runs record
commit cbc8064, not 8b68c90. The author confirmed the earlier decisions, chose dunjhkko for Prithvi tiny
Flood by the highest-validation rule, and confirmed v2 as the release. Analysis 1 of
`docs/analysis_plan.md` was then built on branch `analysis-1-foundation`.

- Commit 2e5450a adds `analysis/config/runs.yaml` (16 runs), `lib/io.py`, `lib/metrics.py` and
  unittest tests. The metrics mirror `utils.py`, with `empty_policy` legacy_zero (default) or exclude.
- Commit 76e80be adds `analysis/01_build_chip_results.py` (sbatch job 8883459, 19 min, 16,168 rows),
  `02_validate_chip_results.py` and `analysis/README.md`.
- All 32 run × eval pairs reproduce `metrics.json` exactly. No events are empty unions.

The Evaluator's prediction rasters are padded to 672 px and mis-georeferenced by 80 px; no logits are
saved. `docs/analysis_plan.md` step 1 was corrected: Flood TerraMind and DOFA also predict the ignore
class on a few valid test pixels (79 and 206).

## 2026-12-04 — Rebuilt STATUS.md from evidence; canonical runs decided

This session rebuilt `docs/STATUS.md` read-only from git (HEAD 0f43459), `configs/`, `sweeps/`,
`slurm/`, `data/experiments/`, `data/slurm_logs/`, W&B project `Crop-Damage-Benchmark`, notebooks 0–9,
and `docs/BFC-BenchV8.docx`. No code, configs, jobs or experiment outputs were changed. It found 19
finished encoder × hazard × variant cells, each with an evaluated run and per-event metrics and rasters.
AlphaEarth has configs only. The author then fixed the canonical runs. The bandfix runs are canonical for
TerraMind (Flood wx9bdmmr, Burnt 5klkjnmn) and CROMA (Flood 3fzhtojh, Burnt 9hrvogj4). Prithvi tiny Flood
is dunjhkko (test 0.408, OOD 0.338), replacing a06nmk23. The original-band runs and the CROMA pooled run
tx4rqh2x go to an appendix ablation. Both Prithvi sizes are reported, and AlphaEarth is excluded for now.
The unequal tuning budget is accepted and will be stated in the paper, and S1-less chips (22 Flood, 30
Burnt test) stay excluded. `v2_resharded` is the dataset of record, Flood covers 66 countries, and the
hold-out is called the "OOD location". The USA control is internal only. The October runs used code
first committed on 2026-11-30 (7dae660, 0f43459), recorded in W&B as 8b68c90, so the run code may not be
recoverable. To do: regenerate the Flood headline table with dunjhkko (`result_analysis/flood_main/`
still uses a06nmk23) and correct the README.
