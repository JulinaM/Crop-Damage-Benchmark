# CropDamage Benchmark — Claude Code guide

Benchmark of geospatial foundation models (GFMs) for mapping **damaged vs unaffected
cropland** from bi-temporal Sentinel-1 + Sentinel-2, evaluated on **unseen events and an
unseen country**. Target: a top remote-sensing / AI venue. Public overview: `README.md`.
Current state of experiments: `docs/STATUS.md` (read it at the start of a session).

## Repo layout

```
crop_damage/                 # the package — run as `python -m crop_damage`
  main.py                    # Hydra entry: build loaders → encoder/fusion/decoder → Trainer → Evaluator
  Trainer.py, Evaluator.py   # training loop; holdout eval on the "best" checkpoint
  datasets/AgDamageShardDataset.py   # WebDataset shard reader; split comes from manifest.parquet
  models/encoders.py         # build_encoder registry → Encoder_{TerraMind,Prithvi,CROMA,DOFA,AlphaEarth,UNet}.py
  models/change_fusion.py    # Siamese pre/post fusion (diff / concat / cross-attn)
  models/Decoder_UNet2D.py   # shared U-Net decoder ("multi-scale tokens" contract)
  models/bands.py            # per-encoder band selection / input adapters
  models/third_party/croma_model.py  # vendored antofuller/CROMA — do not edit
  utils/                     # losses, eval_checkpoint, best_sweep_run, collect_loho_results, reconstruct_tiff_to_png
  examples/*.ipynb           # LEGACY exploratory notebooks — reference only, do not extend or import from
configs/
  base.yaml, dataset/{flood,burnt,pooled,control_usa}.yaml, eval_sets/
  segmentation/<encoder>_<hazard>[_bandfix][_sweep].yaml
sweeps/                      # W&B sweep definitions (one per encoder × hazard)
slurm/                       # sbatch scripts: <encoder>.slurm, sweep_agent, eval_sweep_best, eval_external_usa
dataset_construction/        # AlphaEarth fetch, control-chip packaging
data/input/                  # repackaging, OOD selection, split scripts (stratification/)
data/experiments/            # Hydra run outputs: out.log, checkpoints/, eval outputs
docs/                        # manuscript (BFC-BenchV8.docx), figures/, methods/, STATUS.md, LOG.md
analysis/                    # NEW results analysis (see "Analysis rules")
```

## Analysis rules

- All result analysis lives in `analysis/`, written as numbered Python scripts
  (`analysis/01_inventory.py`, `02_...`) that read saved artifacts and write to
  `analysis/tables/` and `analysis/figures/`. Notebooks are allowed only for viewing outputs,
  never as the place where a number is computed.
- Shared code (metric computation, bootstrap, loading run artifacts) goes in
  `analysis/lib/`, used by every script — one implementation of macro-by-event IoU, not one per notebook.
- Every table and figure must be reproducible from a single command listed in `analysis/README.md`.
- `crop_damage/examples/` is legacy. Read it to learn what was tried; reimplement anything
  you need in `analysis/`. If a new result disagrees with a legacy notebook, report it.

## Memory and logging

- `docs/STATUS.md` = current state (overwrite as things change). `docs/LOG.md` = dated
  history (append only). Run `/wrap-up` at the end of every session that changed anything.
- If something in STATUS.md contradicts what you find in files or W&B, trust the evidence and flag it.

## Environment and commands

- Conda env: **`lora`** (the one `slurm/*.slurm` activate). `requirements.txt` is a stale
  OS freeze — never `pip install -r` it. Add packages to `lora` and record them in `environment.yml`.
- Train + evaluate one config: `python -m crop_damage --config-name=segmentation/terramind_flood`
- Override from CLI (Hydra): `... model.learning_rate=1e-4 train_loader.max_chips=64 use_wandb=false`
- Smoke test before any SLURM launch:
  `python -m crop_damage --config-name=segmentation/<cfg> train_loader.max_chips=16 validation_loader.max_chips=8 use_wandb=false <epochs-key>=1`
- Sweep: `wandb sweep sweeps/<name>.yaml` then `sbatch slurm/sweep_agent.slurm <entity>/<project>/<sweep_id>`
- Re-evaluate a sweep's best run: `slurm/eval_sweep_best.slurm` (uses `utils/best_sweep_run.py`, `utils/eval_checkpoint.py`)

## HPC rules

- **Never train or run GPU jobs on the login node.** Anything beyond a CPU smoke test or
  analysis of saved results goes through `sbatch`. Check jobs with `squeue -u $USER`.
- Compute nodes have unreliable internet: no runtime weight downloads. Checkpoints live under
  `data/checkpoints/<model>/` and are referenced by local path in the config.
- Don't delete or overwrite anything in `data/experiments/` or W&B — results are the paper.
  Write new analysis outputs to `analysis/` instead.

## Benchmark contract (do not violate)

- One sample = the 5-tuple (S1 pre/post, S2 pre/post, label) + json sidecar. Never load or split a modality on its own.
- The split is defined by `manifest.parquet` (`split` column, frozen as `split_v1`). Code reads
  it; it never re-shuffles chips or splits an event across train/val/test.
- Test sets: unseen events (`test`) and an unseen country per hazard (OOD: Philippines for
  Flood, South Africa for Burnt). Tune on val only; evaluate test/OOD once on the selected checkpoint.
- Headline metric: IoU and F1 on the damaged class, **macro-averaged over events**, with 95%
  event-level bootstrap CIs. Also report pixel-pooled micro. Report hazards separately, never pooled.
- Fairness: same Siamese encoder → change-fusion → U-Net decoder, same tuning budget, same
  input size for every encoder. Model-specific handling lives only in the encoder wrapper /
  input adapter. Known asymmetries (e.g. CROMA's 4 decoder levels, its 120 px pretraining) are
  documented in `docs/methods/` and must be stated, not hidden.

## Code conventions

- Extend what exists: new behavior = new YAML + small adapter, not a new training loop.
- New encoder: `models/Encoder_<Name>.py` + register in `models/encoders.py` + bands in
  `models/bands.py` + `configs/segmentation/<name>_<hazard>.yaml` + `sweeps/<name>_<hazard>.yaml`.
- Every run logs model, hazard, frozen/finetune, split version, seed, and per-event metrics.
- Prose docs in this repo are written in paragraphs, not bullet dumps.

## Working style

- Non-trivial work starts in plan mode; get the plan approved before editing.
- One task per branch; commit small and often with clear messages.
- When unsure whether a config or result is current (e.g. `*_bandfix` vs the original), check
  `docs/STATUS.md` or ask — don't guess.