# Experiment status

_Rebuilt 2026-12-04 from evidence by `/rebuild-status`. Sources: `git log`, `configs/`, `sweeps/`,
`slurm/`, `data/experiments/`, `data/slurm_logs/`, W&B project
`julinam-kent-state-university/Crop-Damage-Benchmark` (read-only), `crop_damage/examples/*.ipynb`,
`docs/BFC-BenchV8.docx`, and the manifests under `/fs/ess/PGS0413/AgDamage_Benchmark_v2_resharded/`.
Run folders are `data/experiments/sweeps/<cell>/<date>_<wandb id>`; below they are named by W&B id._

## Decisions (2026-12-04, by the author)

The headline table uses the bandfix runs for TerraMind and CROMA. The original (shifted-band) TerraMind
and CROMA runs and the CROMA pooled run are kept as an appendix ablation. For Prithvi tiny Flood the
canonical run is the one with the better validation score across both of its sweeps, dunjhkko. Prithvi
tiny and Prithvi 100M both go in the paper. The unequal tuning budget is accepted as it is. Following
the CLAUDE.md fairness rule, the paper must state it. AlphaEarth will probably be excluded and may be
added at a later scale-up. The dataset of record is `/fs/ess/PGS0413/AgDamage_Benchmark_v2_resharded/`,
the reshard the author created. Dataset facts such as country counts follow the data paper (BFC-BenchV8).
Chips without S1 (22 Flood and 30 Burnt test chips) stay excluded, and the paper states this. The
external USA control is for internal analysis only and is not reported. No Burnt equivalent is needed.
The uncommitted edits to notebooks 3 and 5 are kept as they are.

Follow-up decisions on the same day. Prithvi tiny Flood is reported as dunjhkko (test 0.408, OOD
0.338). Flood covers 66 countries, as the data paper says. Pooled training is limited to an
appendix or ablation and is not a current focus. AlphaEarth is excluded for now. The paper refers to the
Flood hold-out as the "OOD location" and does not name a country. The code of the October runs was
not committed until November and may not be recoverable. Reproducibility of the reported numbers
therefore rests on re-running from the current code.

## How to read the numbers

All metrics are on the damaged class. "Val" is W&B `best/IoU`: the validation IoU at the
lowest-val-loss epoch, which is what `crop_damage/utils/best_sweep_run.py` ranks on. Test and OOD
are event-macro IoU with the 95% event bootstrap CI, read from `<run>/<eval>/metrics.json`
(`in_distribution` = manifest split `test`; `ood_flood` / `ood_holdout` = split `ood_holdout`;
`external_usa` = `data/input/control_usa`, 23 Sen1Floods11 USA chips). Every evaluated run also has
per-event metrics in `metrics.json` and one prediction GeoTIFF per chip in `<eval>/geotiffs/`
(Flood 959 test / 68 OOD, Burnt 923 test / 71 OOD). The evaluated chip counts are lower than the
manifest's (Flood test 981 chips / 251 events, Burnt 953 / 290) because the loader drops chips
without S1 (`has_s1`, `AgDamageShardDataset.py:206-208`); the OOD sets lose none.

All sweep training used patch size 224, frozen encoder (U-Net: trained from scratch), cross-attention
fusion (`attention_based_cross_time_fusion`), CE loss, batch 16 (TerraMind random sweeps also tried
8), `num_augmentations: 1`, data root `AgDamage_Benchmark_v2_resharded` (manifest dated 2026-09-17).
W&B state "crashed" on ~5 of 7 trials per grid sweep is Hyperband early termination (`wandb_agent`
"Agent received command: stop", e.g. `data/slurm_logs/sweep_7721777_2.err`), not a failure.

## Experiment matrix

| Hazard | Encoder | Variant | Config | W&B sweep(s) | Evaluated run | Finished? | Val IoU | Test IoU [95% CI] | OOD IoU [95% CI] | USA ctrl | Per-event + rasters | Last mod. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flood | TerraMind | original (bands shifted) | terramind_flood_sweep | 9u70vund (random, 12) + 9czvdvre low_lr (3) | cmtyfb4m | yes | 0.5863 | 0.444 [0.415, 0.473] | 0.354 [0.266, 0.451] | – | yes | 2026-10-06 |
| Flood | TerraMind | bandfix | terramind_flood_bandfix_sweep | 7p8e7y4r (grid, 3 lr) | wx9bdmmr | yes | 0.5988 | 0.4625 [0.435, 0.489] | 0.3605 [0.271, 0.450] | 0.282 | yes | 2026-10-30 |
| Flood | CROMA | original (bands shifted) | croma_flood_sweep | 4ib34y37 (grid, 7) | 9hewmeuj | yes | 0.5932 | 0.456 [0.429, 0.484] | 0.367 [0.282, 0.459] | – | yes | 2026-10-08 |
| Flood | CROMA | bandfix | croma_flood_bandfix_sweep | s2tvjghx (3) + xg29dwue lr2 (2) | 3fzhtojh | yes | 0.5956 | 0.4529 [0.425, 0.480] | 0.3647 [0.280, 0.458] | 0.286 | yes | 2026-10-30 |
| Flood | Prithvi tiny | 12 ep | prithvi_flood_sweep | u52xuffl (grid, 7) | dunjhkko | yes | 0.5598 | 0.408 [0.382, 0.433] | 0.338 [0.271, 0.412] | – | yes | 2026-10-07 |
| Flood | Prithvi tiny | long (24 ep) | prithvi_flood_sweep + `trainer.n_epochs=24` | 6z7uyprj (2) | a06nmk23 | yes | 0.5559 | 0.4074 [0.380, 0.433] | 0.3034 [0.217, 0.396] | 0.242 | yes | 2026-10-30 |
| Flood | Prithvi 100M | – | prithvi100_flood_sweep | g0xua9ry (grid, 7) | sye3213j | yes | 0.5716 | 0.4254 [0.399, 0.451] | 0.358 [0.283, 0.436] | 0.273 | yes | 2026-10-30 |
| Flood | DOFA | – | dofa_flood_sweep | 04yi1s7y (grid, 7) | 764rdh7u (folder `_best`) | yes (W&B: Hyperband-stopped at ep 8+, best ckpt ep 7) | 0.5554 | 0.3942 [0.368, 0.422] | 0.3203 [0.249, 0.402] | 0.271 | yes | 2026-10-30 |
| Flood | U-Net (scratch) | 24 ep | unet_flood_sweep + `trainer.n_epochs=24` | oow4gnx3 (grid, 7) | rx7ao3te | yes | 0.6292 | 0.5007 [0.470, 0.532] | 0.366 [0.270, 0.474] | 0.331 | yes | 2026-10-30 |
| Flood | AlphaEarth | – | alphaearth_flood(_sweep) | none | none | – | – | – | – | – | – | config only |
| Burnt | TerraMind | original (bands shifted) | terramind_burnt_sweep | stvsdb71 (random, 12) | zpfghpel | yes | 0.6191 | 0.569 [0.546, 0.594] | 0.302 [0.241, 0.362] | – | yes | 2026-10-06 |
| Burnt | TerraMind | bandfix | terramind_burnt_bandfix_sweep | 8bb4pl6r (grid, 4) | 5klkjnmn | yes | 0.6354 | 0.5898 [0.567, 0.613] | 0.3513 [0.273, 0.426] | – | yes | 2026-10-29 |
| Burnt | CROMA | original (bands shifted) | croma_burnt_sweep | d2up0f8x (grid, 7) | me2qbx1d | yes | 0.6145 | 0.565 [0.540, 0.588] | 0.324 [0.251, 0.395] | – | yes | 2026-10-09 |
| Burnt | CROMA | bandfix | croma_burnt_bandfix_sweep | psjlpkpv (grid, 4) | 9hrvogj4 | yes | 0.6133 | 0.5619 [0.539, 0.585] | 0.3342 [0.263, 0.412] | – | yes | 2026-10-29 |
| Burnt | Prithvi tiny | – | prithvi_burnt_sweep | hphys65v (grid, 7) | dxaxf86k | yes | 0.6190 | 0.5793 [0.554, 0.602] | 0.3506 [0.277, 0.422] | – | yes | 2026-10-07 |
| Burnt | Prithvi 100M | – | prithvi100_burnt_sweep | drc0p0w5 (grid, 7) | kyymghjt | yes | 0.6226 | 0.5760 [0.552, 0.599] | 0.3683 [0.291, 0.440] | – | yes | 2026-10-16 |
| Burnt | DOFA | – | dofa_burnt_sweep | 7ju5rd3v (grid, 7) | 8no2d5rk | yes | 0.6144 | 0.5638 [0.539, 0.587] | 0.3461 [0.267, 0.429] | – | yes | 2026-10-20 |
| Burnt | U-Net (scratch) | 24 ep | unet_burnt_sweep + `trainer.n_epochs=24` | c23vz414 (grid, 7) | gfykqs36 (folder `_best`) | yes | 0.6464 | 0.6002 [0.576, 0.624] | 0.4001 [0.311, 0.491] | – | yes | 2026-10-15 |
| Pooled | CROMA | original (bands shifted) | croma_pooled_sweep | m9eu54dw (grid, 7) | tx4rqh2x | yes | 0.5976 | Flood 0.428 / Burnt 0.557 | Flood 0.342 / Burnt 0.313 | – | yes | 2026-10-23 |

Each evaluated run was picked by `slurm/eval_sweep_best.slurm` → `best_sweep_run.py` on the sweep id(s)
shown, as logged in `data/slurm_logs/eval_best_*.out` (e.g. `eval_best_8166563.out` ranks s2tvjghx+xg29dwue
together), except the two original TerraMind cells, which have no `eval_best` log and were evaluated
in-folder on 2026-10-06 (`<run>/eval.log-0`). External USA scores come from `slurm/eval_external_usa.slurm`
(job 8216529, 2026-10-30), Flood only.

**Legacy runs, not comparable.** `data/experiments/segmentation/segmentation_split_by_only_severity/`
holds 14 runs from 2026-08-17 to 2026-09-08 (TerraMind, CROMA, Prithvi; 2–10 epochs; patch 224 or 512;
data roots `J_AgDamage/AgDamage_v2`, `AgDamage_Benchmark_v1` or `v2_resharded`). Their test sets
(Flood 982 chips / 248 events, Burnt 898 / 272) predate the 2026-09-17 manifest, so they used a
superseded split (commit cbc8064, 2026-09-17, added the current stratification).

## Canonical run per cell

| Hazard | TerraMind | CROMA | Prithvi tiny | Prithvi 100M | DOFA | U-Net |
|---|---|---|---|---|---|---|
| Flood | wx9bdmmr (bandfix) | 3fzhtojh (bandfix) | dunjhkko | sye3213j | 764rdh7u | rx7ao3te |
| Burnt | 5klkjnmn (bandfix) | 9hrvogj4 (bandfix) | dxaxf86k | kyymghjt | 8no2d5rk | gfykqs36 |

Appendix ablation: cmtyfb4m, zpfghpel, 9hewmeuj and me2qbx1d (original bands), and tx4rqh2x (CROMA
pooled, original bands). All are decided by the author on 2026-12-04; the evidence behind them follows.

For TerraMind and CROMA the bandfix runs are canonical. The original
TerraMind and CROMA configs fed every S2 band one slot off (config comments in
`terramind_flood_bandfix_sweep.yaml` and `croma_flood_bandfix_sweep.yaml`; layout verified in notebook 4,
"H_data holds: True"), and `result_analysis/flood_main/build_main_results.py` already uses the bandfix runs.
That gives TerraMind Flood wx9bdmmr, TerraMind Burnt 5klkjnmn, CROMA Flood 3fzhtojh, CROMA Burnt 9hrvogj4.
Prithvi and DOFA select bands by name or fixed index and needed no fix (`Encoder_Prithvi.py:15`
`S2_TO_HLS_INDICES = (0, 1, 2, 7, 9, 10)` maps to B2, B3, B4, B8A, B11, B12 under the shard layout;
`Encoder_DOFA.py` looks bands up in `AGDAMAGE_BAND_LAYOUT`).

Prithvi 100M (Flood sye3213j, Burnt kyymghjt), DOFA (Flood 764rdh7u, Burnt 8no2d5rk) and U-Net
(Flood rx7ao3te, Burnt gfykqs36) each have a single sweep and a single evaluated winner, so they are
high confidence as "the sweep's selected run", subject to the budget question below.

For Prithvi tiny Flood the canonical run is dunjhkko (val 0.5598, 12 epochs; test 0.4082 [0.382, 0.433],
OOD 0.3377 [0.271, 0.412]). The 24-epoch `prithvi_flood_long` sweep was ranked on its own
(`eval_best_7707847.out`) and picked a06nmk23 (val 0.5559). Ranked together with the 12-epoch sweep,
dunjhkko wins. `result_analysis/flood_main/` and `eval_external_usa.slurm` still use a06nmk23, so the
Flood headline table there is out of date for this cell (OOD 0.303 there vs 0.338 canonical). Prithvi
tiny Burnt is dxaxf86k.

CROMA pooled tx4rqh2x is the only pooled run and uses the shifted bands. It goes to the appendix ablation.

## Inconsistencies

**Bandfix vs original.** Original TerraMind and CROMA results (cmtyfb4m, zpfghpel, 9hewmeuj, me2qbx1d,
tx4rqh2x) were computed with the S2 bands shifted by one and should not be reported as the encoder's
score. The fix barely moved CROMA (Flood test 0.456 → 0.453, Burnt 0.565 → 0.562) but helped TerraMind
(Flood 0.444 → 0.463, Burnt 0.569 → 0.590; Burnt OOD 0.302 → 0.351).

**Unequal tuning budget (accepted, must be stated in the paper).** CLAUDE.md and the README promise the same budget for every encoder, but the
sweeps differ. U-Net trains for 24 epochs, every other encoder for 12 (`sweeps/unet_*.yaml` override).
The bandfix sweeps tried 3–4 learning rates (CROMA Flood 5 after the lr2 follow-up) against 7 for
Prithvi, DOFA, U-Net and the original CROMA. The original TerraMind sweeps were 12-trial random searches
over lr ≥ 1e-4, with a Flood-only low-lr follow-up. Prithvi tiny Flood had an extra 24-epoch sweep.

**Selection is not uniform for TerraMind Flood (original).** The evaluated run cmtyfb4m (val 0.5863) is
the winner of 9u70vund alone; the follow-up sweep 9czvdvre has e768hljk at 0.5911, which was never
evaluated. This only affects the appendix ablation. The Prithvi tiny Flood case is resolved above.

**Hyperband vs early-stopping.** Grid sweeps used Hyperband (`min_iter: 3, eta: 2`, e.g. `sweeps/croma_flood.yaml`),
which stops most trials after 3–8 epochs, while the bandfix sweeps ran all trials to completion (all
"finished" in W&B). The same lr can therefore get different training lengths across cells.

**Run folders renamed after evaluation.** `unet_burnt/..._gfykqs36_best` and `dofa_flood/..._764rdh7u_best`:
their `metrics.json` `checkpoint` field and `eval.log-0` point to the folder without `_best`.

**Code provenance.** Every checked run's W&B metadata records commit 8b68c90 (2026-10-09), but DOFA
(`Encoder_DOFA.py`), `bands.py`, the bandfix configs and the DOFA/Prithvi100/U-Net/bandfix sweep files
were first committed in 7dae660 and 0f43459 on 2026-11-30. The runs therefore ran on an uncommitted
working tree, and no diff was saved with them (`wandb/run-*/files/` has no `diff.patch`). The exact code
of any October run is unknown.

**Chip size.** The paper and README describe 512 × 512 chips; every sweep trains and predicts on 224 px
sliding-window patches (`patch_size: 224`, `AgDamageShardDataset.py:257-278`). The legacy runs mixed 224
and 512 (`croma_2026-08-19_223723`, `terramind_burnt_2026-08-19_221759`). Not a contradiction, but the
paper needs to state it.

**Flood country metadata.** The Flood manifest has `country` null for 4,709 of 5,102 chips (all
`source == groundsource`), including all 68 OOD chips, so "Philippines" as the Flood OOD country rests only on
`split_summary.json`. The data paper does not name an OOD country. The README says Flood covers 33
countries (the non-null count); the manuscript says 66. Per the 2026-12-04 decision the data paper's 66
holds, and the README should be corrected.

**Dataset version (resolved: v2_resharded).** The manuscript points to
`huggingface.co/datasets/eadrah/AgDamage_Benchmark_v1` and the README to `eadrah/AgDamage_Benchmark`.
Every canonical run trained on `/fs/ess/PGS0413/AgDamage_Benchmark_v2_resharded`, which is the dataset
of record. Both links should name the release that matches it. Chip and event counts in Table 1
(5,102 / 4,786 chips; 1,297 / 1,463 events) match the v2_resharded manifests.

**README claims vs code.** The README says S2 has 12 bands; the shards carry 11 S2 bands (B2–B12 without
B10) plus NDVI, no B1 (`bands.py`, notebook 4). Its encoder list omits DOFA, which has finished runs,
and lists AlphaEarth as planned (it has configs, `Encoder_AlphaEarth.py` and `sweeps/alphaearth_flood.yaml`,
but no runs or W&B sweep). The quick start shows `pip install` instead of the `lora` env.

**Paths referenced by CLAUDE.md that do not exist:** `analysis/`, `docs/methods/`, `docs/LOG.md`.
`data/checkpoints/` holds only `croma/`.

**Manuscript.** BFC-BenchV8 is a data paper: it reports dataset statistics and no model results, so no
model number in it can be checked against a run. Notebook 6 notes that it describes the Burnt label
composites as the same imagery the models receive, but stored dNBR and input dNBR correlate at only 0.879.

## Prior analysis

`0_inspect_chips` is an empty stub. `1_holdout_output_demo` (2026-08-20) plots predictions of the
then-latest TerraMind run, a viewer with no finding. `3_reconstruct_test_tiles` (uncommitted edits) writes
Flood example tiles for the water shortcut and six encoders to `result_analysis/flood_default`,
`flood_representative` and `flood_phenology`; it is a figure generator with no finding.
`4_confirm_s2_band_order` shows that the shard S2 layout is B2–B12 (no B10) + NDVI, not the B1–B12 layout
the models expect, and this motivated bandfix.
`5_water_shortcut_baseline` (uncommitted edits; findings of 2026-10-30) finds that Flood labels follow
GFM persistence ≥ 10% (98.8% match), and that a single-date VV < −14.75 dB shortcut scores test 0.396 /
OOD 0.333, tied with DOFA and Prithvi tiny. The positive control came out low (0.279), so H1, that the
labels hold more than water, is not supported.
`6_burnt_dnbr_and_breakdowns` (2026-10-30) finds that a plain dNBR > 100 rule beats every Burnt model
(test 0.628 vs 0.600, OOD 0.530 vs 0.400) and that per-column normalization appears to erase the change
signal. Clean chips raise Flood scores without changing the ranking, and Flood models lean on S1.
`7_flood_label_construction` (2026-11-04) finds that the label rule (crop, not excluded, persistence
≥ ~10%) reproduces ~99% of labels. Circularity with the model's S1 input is partial: one S1 image
reproduces ~40% of the label overlap. It proposes an optical-only run as a test.
`8_flood_phenology_analysis` (2026-11-30) finds peak/maturity ≈ 0.1 IoU easier than green-up for every
model, robust to flooded-share matching. The ranking is unchanged by stage. Models gain most over the
shortcut in the growing season. OOD can't test stage.
`9_read_chip_metadata` is a chip-sidecar viewer with no finding.
`result_analysis/flood_main/` (2026-11-30, script outside `analysis/`) builds the Flood headline table;
its values match the bandfix / a06nmk23 `metrics.json` files exactly.

## To do

1. The Flood headline table in `result_analysis/flood_main/` still uses a06nmk23 for Prithvi tiny
   (OOD 0.303). Regenerate it with dunjhkko (OOD 0.338) in `analysis/`, per the CLAUDE.md analysis rules.
2. The README needs correcting: Flood covers 66 countries (not 33), the S2 input is 11 bands + NDVI,
   DOFA should be added to the encoder list, AlphaEarth should be removed from it, and the dataset link
   should point to the release that matches `v2_resharded`.
3. The paper's methods must state the unequal tuning budget, that chips without S1 are excluded, and the
   224 px training patches.

## Open questions

None at present.
