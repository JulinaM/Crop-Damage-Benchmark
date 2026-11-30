"""
Print the local run directory of a W&B sweep's best run (highest best/IoU,
the validation metric the sweeps optimise). Refuses while trials are still
running, so a winner is never picked from a half-finished sweep.

    python3 -m crop_damage.utils.best_sweep_run <entity>/<project>/<sweep_id>[+<entity>/<project>/<sweep_id>...]

Several sweeps joined with "+" are ranked together, e.g. a follow-up sweep
that extends an earlier sweep's learning-rate grid. ("+" rather than "," so
the list survives `sbatch --export`, which splits on commas.)

The ranking table goes to stderr; stdout is just the run directory.
"""
import sys
import time
from pathlib import Path

import wandb

SWEEPS_DIR = Path(__file__).resolve().parents[2] / "data/experiments/sweeps"
METRIC = "best/IoU"
RUNNING_RECHECKS = 6
RUNNING_RECHECK_S = 60


def main() -> None:
    sweep_ids = [sweep_id for sweep_id in sys.argv[1].split("+") if sweep_id]
    # W&B can list a trial as running for a few minutes after its job has
    # ended, so re-check before refusing.
    for attempt in range(RUNNING_RECHECKS):
        api = wandb.Api(timeout=60)
        runs = [run for sweep_id in sweep_ids for run in api.sweep(sweep_id).runs]
        running = [run.id for run in runs if run.state == "running"]
        if not running:
            break
        if attempt < RUNNING_RECHECKS - 1:
            print(f"Trial(s) {running} still listed as running; re-checking in {RUNNING_RECHECK_S}s.", file=sys.stderr)
            time.sleep(RUNNING_RECHECK_S)
    else:
        sys.exit(f"Sweep still has running trial(s): {running}. Wait for them to finish.")

    scored = sorted(
        (run for run in runs if isinstance(run.summary.get(METRIC), float)),
        key=lambda run: run.summary[METRIC],
        reverse=True,
    )
    if not scored:
        sys.exit(f"No run in sweep(s) {sys.argv[1]} has logged {METRIC}.")

    print(f"{METRIC:>9}  {'run':<10} {'lr':>9}  {'bs':>3}  epochs  state", file=sys.stderr)
    for run in scored:
        print(
            f"{run.summary[METRIC]:9.4f}  {run.id:<10} {run.config['model']['learning_rate']:9.2e}  "
            f"{run.config['train_loader']['batch_size']:3d}  {run.summary.get('val/epoch')!s:>6}  {run.state}",
            file=sys.stderr,
        )

    best = scored[0]
    matches = sorted(path for path in SWEEPS_DIR.glob(f"*/*_{best.id}*") if path.is_dir())
    if len(matches) != 1:
        sys.exit(f"Expected one run dir for {best.id} under {SWEEPS_DIR}, found {len(matches)}.")
    print(matches[0])


if __name__ == "__main__":
    main()
