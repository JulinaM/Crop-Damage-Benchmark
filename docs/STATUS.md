# Experiment status

_Rebuilt 2026-12-04 by `/rebuild-status`, read-only, from evidence only. Sources: `git log` (HEAD
07213d3), `configs/`, `sweeps/`, `slurm/`, `data/experiments/`, `data/slurm_logs/`, W&B project
`julinam-kent-state-university/Crop-Damage-Benchmark` (20 sweeps, 122 runs, none outside a sweep),
`crop_damage/examples/*.ipynb`, `docs/BFC-BenchV8.docx`, and the manifests in
`/fs/ess/PGS0413/AgDamage_Benchmark_v2_resharded/`. Runs are named by W&B id; their folders are
`data/experiments/sweeps/<cell>/<date>_<id>`. The previous STATUS.md (commit 0e0363b) was not used as a
source for facts. Its earlier author decisions were confirmed by the author and are carried over below._

## Decisions (by the author, confirmed 2026-12-04)

- **Canonical runs.** The bandfix runs are canonical for TerraMind and CROMA. The original-band runs
  are kept only as an appendix ablation.
- **Selection rule.** The run with the highest validation `best/IoU` across all of a cell's sweeps is
  canonical. For Prithvi tiny Flood that is dunjhkko, not a06nmk23.
- **Encoders reported.** Both Prithvi sizes are reported. AlphaEarth is excluded for now.
- **Tuning budget.** The budget differs across encoders. It is accepted as is and stated as a
  limitation in the paper; nothing is re-run to equalize it.
- **Excluded chips.** Chips without S1 (22 Flood and 30 Burnt test chips) stay excluded, and the paper
  says so.
- **USA control.** It is for internal analysis only and is not reported.
- **Dataset facts.** The dataset of record is `AgDamage_Benchmark_v2_resharded`, which is the public v2 release. Flood covers 66
  countries, as the data paper says. The Flood hold-out is the Philippines and the Burnt hold-out is South
  Africa. The paper refers to the Flood hold-out as the "OOD location".
- **Excluded from the paper for now:**
  - pooled training results (CROMA tx4rqh2x);
  - the water-shortcut baseline (notebook 5);
  - the dNBR baseline (notebook 6);
  - the normalization question (notebook 6).
- **Reproducibility.** The code of the October runs is not recoverable. Reported numbers are to be
  reproduced by re-running from the current code.

## How to read the numbers

All metrics are for the damaged class. "Val" is W&B `best/IoU`, the validation IoU at the epoch with
the lowest validation loss. `crop_damage/utils/best_sweep_run.py` ranks runs on it. Test and OOD are
event-macro IoU with a 95% event bootstrap CI, read from `<run>/<eval>/metrics.json`. The eval folders
map to splits as follows: `in_distribution` is the manifest's `test` split, `ood_flood` and
`ood_holdout` are its `ood_holdout` split, and `external_usa` is the 23 chips in
`data/input/control_usa` (`configs/dataset/control_usa.yaml`). Every evaluated run has per-event metrics in
`metrics.json` and one prediction GeoTIFF per chip in `<eval>/geotiffs/`.

Evaluated sets: Flood test has 959 chips from 245 events and Flood OOD has 68 chips from 21 events.
Burnt test has 923 chips from 280 events and Burnt OOD has 71 chips from 22 events (all `metrics.json`).
The manifests hold Flood test 981 chips / 251 events and Burnt test 953 / 290. The loader drops chips
whose `has_s1` is false (`AgDamageShardDataset.py`, "dropping … chips with no S1 data"). That removes
22 Flood and 30 Burnt test chips. No OOD chips are dropped.

All sweep runs share the same setup (`.hydra/config.yaml`): 224 px training patches, a frozen encoder
(U-Net trains from scratch), CE loss, `num_augmentations: 1`, `ReduceLROnPlateau`, early-stop patience 4,
batch size 16 (the TerraMind random sweeps also tried 8), and data root `AgDamage_Benchmark_v2_resharded`
(manifests dated 2026-09-17). W&B marks most grid-sweep trials "crashed". These are Hyperband stops:
72 of 122 `data/slurm_logs/sweep_*.err` files contain "Agent received command: stop". All 20 sweeps are
still in state `RUNNING` in W&B, which is cosmetic only.

## Experiment matrix

| Hazard | Encoder | Variant | Sweep config | W&B sweep (trials) | Best run | Finished? | Val | Test [95% CI] | OOD [95% CI] | USA ctrl | Per-event + rasters | Last mod. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flood | TerraMind | original bands | terramind_flood_sweep | 9u70vund (random, 12) + 9czvdvre low_lr (3) | cmtyfb4m (eval'd); e768hljk higher val, not eval'd | yes | 0.5863 (e768hljk 0.5911) | 0.444 [0.415, 0.473] | 0.354 [0.266, 0.451] | – | yes | 2026-10-06 |
| Flood | TerraMind | bandfix | terramind_flood_bandfix_sweep | 7p8e7y4r (grid, 3) | wx9bdmmr | yes | 0.5988 | 0.4625 [0.435, 0.489] | 0.3605 [0.271, 0.450] | 0.282 | yes | 2026-10-30 |
| Flood | CROMA | original bands | croma_flood_sweep | 4ib34y37 (grid, 7) | 9hewmeuj | yes | 0.5932 | 0.4559 [0.429, 0.484] | 0.3668 [0.282, 0.459] | – | yes | 2026-10-08 |
| Flood | CROMA | bandfix | croma_flood_bandfix_sweep | s2tvjghx (3) + xg29dwue lr2 (2) | 3fzhtojh | yes | 0.5956 | 0.4529 [0.425, 0.480] | 0.3647 [0.280, 0.458] | 0.286 | yes | 2026-10-30 |
| Flood | Prithvi tiny | 12 ep | prithvi_flood_sweep | u52xuffl (grid, 7) | dunjhkko | yes | 0.5598 | 0.4082 [0.382, 0.433] | 0.3377 [0.271, 0.412] | – | yes | 2026-10-07 |
| Flood | Prithvi tiny | long, 24 ep | prithvi_flood_sweep + n_epochs=24 | 6z7uyprj (grid, 2) | a06nmk23 | yes | 0.5559 | 0.4074 [0.380, 0.433] | 0.3034 [0.217, 0.396] | 0.242 | yes | 2026-10-30 |
| Flood | Prithvi 100M | – | prithvi100_flood_sweep | g0xua9ry (grid, 7) | sye3213j | yes | 0.5716 | 0.4254 [0.399, 0.451] | 0.3580 [0.283, 0.436] | 0.273 | yes | 2026-10-30 |
| Flood | DOFA | – | dofa_flood_sweep | 04yi1s7y (grid, 7) | 764rdh7u (folder `_best`) | stopped by Hyperband in epoch 9/12; best ckpt epoch 7 | 0.5554 | 0.3942 [0.368, 0.422] | 0.3203 [0.249, 0.402] | 0.271 | yes | 2026-10-30 |
| Flood | U-Net (scratch) | 24 ep | unet_flood_sweep + n_epochs=24 | oow4gnx3 (grid, 7) | rx7ao3te | yes | 0.6292 | 0.5007 [0.470, 0.532] | 0.3660 [0.270, 0.474] | 0.331 | yes | 2026-10-30 |
| Flood | AlphaEarth | – | alphaearth_flood_sweep | none | none | – | – | – | – | – | – | configs only (0f43459) |
| Burnt | TerraMind | original bands | terramind_burnt_sweep | stvsdb71 (random, 12) | zpfghpel | yes | 0.6191 | 0.5691 [0.546, 0.594] | 0.3015 [0.241, 0.362] | – | yes | 2026-10-06 |
| Burnt | TerraMind | bandfix | terramind_burnt_bandfix_sweep | 8bb4pl6r (grid, 4) | 5klkjnmn | yes | 0.6354 | 0.5898 [0.567, 0.613] | 0.3513 [0.273, 0.426] | – | yes | 2026-10-29 |
| Burnt | CROMA | original bands | croma_burnt_sweep | d2up0f8x (grid, 7) | me2qbx1d | yes | 0.6145 | 0.5645 [0.540, 0.588] | 0.3239 [0.251, 0.395] | – | yes | 2026-10-09 |
| Burnt | CROMA | bandfix | croma_burnt_bandfix_sweep | psjlpkpv (grid, 4) | 9hrvogj4 | yes | 0.6133 | 0.5619 [0.539, 0.585] | 0.3342 [0.263, 0.412] | – | yes | 2026-10-29 |
| Burnt | Prithvi tiny | – | prithvi_burnt_sweep | hphys65v (grid, 7) | dxaxf86k | yes | 0.6190 | 0.5793 [0.554, 0.602] | 0.3506 [0.277, 0.422] | – | yes | 2026-10-07 |
| Burnt | Prithvi 100M | – | prithvi100_burnt_sweep | drc0p0w5 (grid, 7) | kyymghjt | yes | 0.6226 | 0.5760 [0.552, 0.599] | 0.3683 [0.291, 0.440] | – | yes | 2026-10-16 |
| Burnt | DOFA | – | dofa_burnt_sweep | 7ju5rd3v (grid, 7) | 8no2d5rk | yes | 0.6144 | 0.5638 [0.539, 0.587] | 0.3461 [0.267, 0.429] | – | yes | 2026-10-20 |
| Burnt | U-Net (scratch) | 24 ep | unet_burnt_sweep + n_epochs=24 | c23vz414 (grid, 7) | gfykqs36 (folder `_best`) | yes | 0.6464 | 0.6002 [0.576, 0.624] | 0.4001 [0.311, 0.491] | – | yes | 2026-10-15 |
| Pooled | CROMA | original bands | croma_pooled_sweep | m9eu54dw (grid, 7) | tx4rqh2x | yes | 0.5976 | Flood 0.4279 / Burnt 0.5566 | Flood 0.3415 / Burnt 0.3125 | – | yes | 2026-10-23 |

Sources: Val is from W&B. Test, OOD and USA are from `metrics.json`. Selection logs are
`data/slurm_logs/eval_best_<job>.out`: for example, 8166563 ranked s2tvjghx+xg29dwue together, and
7707847 ranked 6z7uyprj alone. The USA control comes from `slurm/eval_external_usa.slurm` (job 8216529) and
covers Flood only. No pooled runs exist for TerraMind, Prithvi, DOFA or U-Net, although
`configs/segmentation/{terramind,prithvi,unet}_pooled.yaml` exist. No leave-one-hazard-out (LOHO)
results exist in the sweeps, although `configs/dataset/burnt.yaml` defines a `loho_flood` eval loader.

**Legacy runs, not comparable.** `data/experiments/segmentation/segmentation_split_by_only_severity/`
holds 14 runs from 2026-08-17 to 2026-09-08 (TerraMind, CROMA and Prithvi). Their test sets are Flood 248
events and Burnt 272, versus 245 and 280 now. That points to an earlier split. Commit cbc8064
(2026-09-17) added the current stratification, and the manifests are dated 2026-09-17.

## Likely canonical run per cell

| Hazard | TerraMind | CROMA | Prithvi tiny | Prithvi 100M | DOFA | U-Net |
|---|---|---|---|---|---|---|
| Flood | wx9bdmmr (high) | 3fzhtojh (high) | dunjhkko (high, by decision) | sye3213j (high) | 764rdh7u (high) | rx7ao3te (high) |
| Burnt | 5klkjnmn (high) | 9hrvogj4 (high) | dxaxf86k (high) | kyymghjt (high) | 8no2d5rk (high) | gfykqs36 (high) |

TerraMind and CROMA: the bandfix runs. Notebook 4 shows the shards carry B2–B12 without B10 plus NDVI,
with no B1 ("H_data holds: True"). The original configs fed those 12 channels as-is to encoders that
expect B1–B12. `Encoder_TerraMind.py` and `Encoder_CROMA.py` only reorder bands when a `bands` or
`optical_bands` list is given, which only the bandfix configs do. `result_analysis/flood_main/` and
notebook 6 already use these runs: their numbers match the four runs' `metrics.json` exactly.

Prithvi and DOFA: these select bands by name or index and needed no fix
(`Encoder_Prithvi.py:15`, `S2_TO_HLS_INDICES = (0, 1, 2, 7, 9, 10)`, i.e. B2, B3, B4, B8A, B11, B12).
Each cell has one sweep and one evaluated winner, and the same runs feed `flood_main` and notebook 6.

U-Net Flood: rx7ao3te barely beats n4je9g1q on val (0.6292 vs 0.6288).

Prithvi tiny Flood is dunjhkko, following the highest-val rule. Ranked across both of its sweeps,
dunjhkko has val 0.5598 against a06nmk23's 0.5559. Its scores are test 0.4082 [0.382, 0.433] and OOD 0.3377
[0.271, 0.412]. a06nmk23 won the 24-epoch follow-up sweep only when that sweep was ranked on its own
(`eval_best_7707847.out`). `flood_main/build_main_results.py`, `eval_external_usa.slurm` and notebook 6
still use a06nmk23. Their test score barely differs (0.407 vs 0.408), but OOD does (0.303 vs 0.338), so
those outputs are out of date for this cell.

CROMA pooled: tx4rqh2x is the only pooled run, and it uses the original bands. It is not reported for
now (see Decisions).

## Inconsistencies

**Bandfix vs original.** The original TerraMind and CROMA runs (cmtyfb4m, zpfghpel, 9hewmeuj, me2qbx1d,
and the pooled tx4rqh2x) used shifted S2 bands. The fix helped TerraMind: Flood test went from 0.444 to
0.463, Burnt test from 0.569 to 0.590, and Burnt OOD from 0.302 to 0.351. It barely changed CROMA:
Flood went from 0.456 to 0.453 and Burnt from 0.565 to 0.562.

**Unequal tuning budget (accepted; stated as a limitation in the paper).** The README ("same W&B search space and budget for every encoder") and
CLAUDE.md promise equal tuning, but the sweeps differ:

- U-Net trains for 24 epochs and every other encoder for 12 (`sweeps/unet_*.yaml`).
- The bandfix sweeps tried 3–4 learning rates, or 5 for CROMA Flood after the lr2 follow-up. They used
  no Hyperband, so every trial ran its full length.
- Prithvi, DOFA, U-Net and the original CROMA sweeps tried 7 learning rates under Hyperband.
- The original TerraMind sweeps were 12-trial random searches over lr ≥ 1e-4 and batch sizes 8 and 16.
- Prithvi tiny Flood got an extra 24-epoch sweep.

**Selection not uniform.** Original TerraMind Flood eva sluated cmtyfb4m, the winner of 9u70vund alone.
The follow-up sweep 9czvdvre has e768hljk at 0.5911, which was never evaluated. This only affects the
appendix ablation. The same issue for Prithvi tiny Flood is resolved by the highest-val rule.

**Run folders renamed after evaluation.** In `dofa_flood/…_764rdh7u_best` and
`unet_burnt/…_gfykqs36_best`, the `checkpoint` field in `metrics.json` (`in_distribution`,
`ood_flood`) still points to the path without `_best`.

**Code provenance.** W&B `wandb-metadata.json` records git commit cbc8064 for the early runs (cmtyfb4m on
2026-10-05, dunjhkko on 2026-10-06) and 8b68c90 for later runs (rx7ao3te, 764rdh7u, wx9bdmmr). But
`Encoder_DOFA.py`, `bands.py`, the bandfix configs and the DOFA, Prithvi100, U-Net and bandfix sweep files
were first committed on 2026-11-30 (7dae660, 0f43459). The October runs therefore ran on uncommitted code,
and none saved a `diff.patch`. The exact code of those runs is unknown. By decision, the reported numbers are to be
reproduced by re-running from the current code.

**Chip size.** The data paper and README describe 512 × 512 chips, but every sweep trains on 224 px
patches. `configs/dataset/burnt.yaml` and `pooled.yaml` default to `patch_size: 512` for training and
eval, and the Burnt and pooled sweep configs override training to 224. The evals still used 224:

- Every Burnt eval took its loaders from `configs/segmentation/terramind_burnt.yaml` (`eval.log`).
- The pooled eval used `configs/eval_sets/pooled_224.yaml`.
- Every saved `<eval>/eval_loader.yaml` says `patch_size: 224`.

So the 512 eval loaders in `burnt.yaml` and `pooled.yaml` were never used, but they are a trap for
anyone who re-runs with them.

**Flood OOD country.** `split_summary.json` gives the Flood OOD region as Philippines and the Burnt one
as South Africa. The Burnt manifest agrees. The Flood manifest has `country` null for 4,709 of 5,102 chips,
so the Flood value cannot be cross-checked there. The author has confirmed the Philippines.

**Country counts (resolved: 66).** The Flood manifest has 33 distinct non-null countries, because 4,709
chips have no country. The README says 33. The manuscript says 66, which is the figure of record. The
README should be corrected. Burnt has 62 everywhere.

**Dataset version (resolved: v2 is the release).** The manuscript links `huggingface.co/datasets/eadrah/AgDamage_Benchmark_v1` and the
README links `eadrah/AgDamage_Benchmark`. Every run trained on `AgDamage_Benchmark_v2_resharded`. The
chip and event totals in manuscript Table 1 (5,102 / 4,786 chips; 1,297 / 1,463 events) match the
v2_resharded manifests.

**README vs code.**

- "Sentinel-2 L2A (12 bands)": the 12 channels are 11 S2 bands plus NDVI (`bands.py`, notebook 4).
- The encoder list omits DOFA, which has finished runs, and lists AlphaEarth as planned, which has no
  runs.
- The quick start uses `pip install`, while CLAUDE.md says to use the `lora` env.

**CLAUDE.md vs repo.** `docs/methods/` does not exist. `analysis/` now exists, but only on branch
`analysis-1-foundation` (see Analysis progress). `data/checkpoints/` holds only `croma/`.

**Manuscript vs analysis.** The manuscript is a data paper with no model results, so no model number in
it can be checked against a run. There are two method-level mismatches:

1. Burnt: it says the S2 inputs are the same composites used for the dNBR labels. Notebook 6 finds that
   stored dNBR and dNBR recomputed from the inputs correlate at a median of 0.879, and the label rule's
   recall is only 0.84–0.94.
2. Flood: it describes labels from the maximum GFM extent plus a persistence layer. Notebook 7 finds
   that persistence ≥ ~10% reproduces ~99% of labels.

The manuscript gives the median S1 post-image offset as 7 days after the event. Notebook 7 gives a
median of 9 days after flood start. These may use different reference dates.

**Previous STATUS.md.** It says `docs/LOG.md` does not exist, but it does (0e0363b). It also says every
checked run records commit 8b68c90, which is wrong for the early runs (see Code provenance).

**Failed evaluation jobs.** `eval_best_7932574` and `7932883` refused to run because trials were still
running. `7795364` has an empty log. Each of those sweeps has a later successful eval.

## Prior analysis

| Notebook | What it did and found |
|---|---|
| `0_inspect_chips` | Prints one chip's label bands. No finding. |
| `1_holdout_output_demo` (2026-08-20) | Viewer for a legacy TerraMind test run. No finding. |
| `3_reconstruct_test_tiles` (uncommitted edits) | Writes Flood example tiles for the shortcut and six encoders to `result_analysis/flood_{default,representative,phenology}`. Figure generator. |
| `4_confirm_s2_band_order` | The shard S2 layout is B2–B12 (no B10) + NDVI, not B1–B12. This motivated bandfix. |
| `5_water_shortcut_baseline` (findings of 2026-10-30; uncommitted edits) | A single-date VV < −14.75 dB shortcut scores test 0.396 and OOD 0.333, tied with DOFA and Prithvi tiny. U-Net is +0.105 on test. No model is significantly better on OOD. The positive control was low (0.279), so the hypothesis that labels hold more than water is not supported. |
| `6_burnt_dnbr_and_breakdowns` (2026-10-30) | A plain dNBR > 100 rule beats every Burnt model: test 0.628 vs 0.600, OOD 0.530 vs 0.400. After pipeline normalization the same index scores like "everything burnt", evidence that normalization removes the change signal. Clean chips raise Flood scores without changing the ranking. Flood models lean on S1. |
| `7_flood_label_construction` (2026-11-04) | The label rule (crop, not excluded, persistence ≥ ~10%) reproduces ~99% of labels. Circularity with the S1 input is partial: one S1 image gives ~40% of the label overlap. Proposes an optical-only run. |
| `8_flood_phenology_analysis` (2026-11-30) | Peak/maturity is easiest and green-up hardest for every model (U-Net 0.578 vs 0.482). This holds after flooded-share matching. The ranking is unchanged by stage, and gains over the shortcut are largest in the growing season. OOD has only senescence and dormant chips, so it cannot test stage. |
| `9_read_chip_metadata` | Chip-sidecar viewer. No finding. |
| `result_analysis/flood_main/` (2026-11-30) | Flood headline table (script, CSV, PDF). Values match the selected runs' `metrics.json`, with a06nmk23 for Prithvi tiny. |

## Known open issues (documented, not acted on)

**Burnt label composites.** The manuscript says the Burnt S2 inputs are the same composites used to
compute the dNBR labels. Notebook 6 finds otherwise: stored dNBR and dNBR recomputed from the model
inputs correlate at a median of 0.879, the median difference is 77 dNBR units, and the label rule's recall
is 0.84–0.94 where it should be near 1. The author is not sure whether the composites are the same. This is
left as it is for now. If it is raised, it is a question for the data author. It is also noted in
"Manuscript vs analysis" above.

**Normalization.** Notebook 6 suggests the pipeline's per-column normalization erases the Burnt change
signal. This is set aside for now (decision 2026-12-04).

## Analysis progress

The analysis plan is `docs/analysis_plan.md`. Analysis 1 (results foundation) is done on branch
`analysis-1-foundation` (commits 2e5450a and 76e80be, not merged or pushed).

- `analysis/data/chip_results.parquet` holds one row per run × eval set × chip: 16 runs (12 canonical
  plus 4 appendix), test and OOD, 16,168 rows. It has pixel counts, damaged fractions, and manifest and
  sidecar metadata. It was built from the saved prediction rasters by sbatch job 8883459.
- `analysis/reports/01_validation.md` shows that all 32 run × eval pairs reproduce `metrics.json`
  exactly, per event, macro and micro, and match the chip and event counts above.
- No event is an empty union, so the empty-event policy does not change any macro IoU.

**Evaluator artifacts.** The saved artifacts have three limits that later analyses must work around:

- Prediction rasters are 672 × 672: the padding is never removed and the transform is the unpadded
  one, so they are mis-georeferenced by 80 px. `analysis/lib/io.py` crops them.
- No logits are saved, so threshold and calibration analyses need a re-evaluation.
- The `metrics.json` CIs are unseeded.

## To do

1. Regenerate the Flood headline table with dunjhkko for Prithvi tiny, in place of a06nmk23. The table
   in `result_analysis/flood_main/` reports OOD 0.303 for this cell, against 0.338 for dunjhkko. Write
   the new version in `analysis/`, following the CLAUDE.md analysis rules. Drop the water-shortcut row
   from the headline table.
2. Correct the README:
   - Flood covers 66 countries, not 33.
   - The S2 input is 11 bands plus NDVI, not "12 bands".
   - Add DOFA to the encoder list and remove AlphaEarth from it.
   - Point the README's dataset link (`eadrah/AgDamage_Benchmark`) to the v2 release. The manuscript's
     `_v1` link also needs changing to v2.
   - Correct the "same budget" claim.
3. The paper's methods section must state:
   - the unequal tuning budget, as a limitation;
   - that chips without S1 are excluded;
   - that training and evaluation use 224 px patches.
4. Re-run the canonical cells from the current code, for reproducibility. The October code is not
   recoverable. Before re-running, make the Evaluator code fixes listed in `docs/analysis_plan.md`:
   - remove the raster padding and fix the transform;
   - save per-chip counts keyed by chip_id;
   - save damaged-class probabilities;
   - seed the bootstrap.
5. Next analysis: Analysis 2, the RQ1 headline table with paired event bootstrap. It is not yet specified
   in `docs/analysis_plan.md`. This covers to-do item 1.

## Open questions

None at present.
