---
description: Rebuild docs/STATUS.md from evidence in the repo, experiment folders and W&B (read-only discovery)

disable-model-invocation: true
---

Rebuild `docs/STATUS.md` from evidence only. The current STATUS.md is an unverified draft:
do not trust any claim in it. This is a read-only discovery task — do not edit code,
configs, notebooks or experiment outputs, and do not launch jobs.

Gather evidence from:

1. `git log --stat` (full history) and `git status` — what changed, when, and why.
2. `configs/`, `sweeps/`, `slurm/` — which encoder × hazard × variant (bandfix, 100M, pooled, low_lr, long…) exist and how they differ (diff related configs).
3. `data/experiments/` — every run folder: its config (`.hydra/config.yaml`), `out.log` (did it finish? best val IoU? holdout results?), checkpoints, and any eval outputs (per-event / per-chip files, prediction rasters). Note file modification dates.
4. W&B, if reachable from this node (`python -c "import wandb; wandb.Api()..."` read-only): list runs and sweeps per project with state, config keys, summary metrics.
5. `crop_damage/examples/*.ipynb` and `utils/*.py` — what analysis was already done and what it concluded (read cell outputs). These are reference only.
6. `docs/BFC-BenchV8.docx` (convert to text with pandoc or python-docx) — what the manuscript currently claims and which numbers it reports.

Then write `docs/STATUS.md` with these sections:

- **Experiment matrix**: one row per encoder × hazard × variant: config, sweep id, best run path, finished?, val metric, test/OOD metric if present, per-event artifacts present?, last modified date.
- **Likely canonical run per cell**, with the reason, and a confidence (high / low).
- **Inconsistencies**: e.g. bandfix vs original, chip size 224 vs 512, numbers in the manuscript that don't match any run, README claims not matching code.
- **Prior analysis**: one line per notebook — what it did and its key finding.
- **Questions for me**: everything you could not determine from evidence.

Every claim must cite its source (file path, run id or commit hash). Write "unknown" rather
than guessing. Show me the draft and the questions before saving.