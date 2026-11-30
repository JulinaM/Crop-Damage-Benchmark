#!/bin/bash

#SBATCH --job-name=eval_best
#SBATCH --account=PGS0413
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -Eeuo pipefail

## USAGE::
# Evaluate a finished sweep's best run (highest val best/IoU) on the test and
# ood_holdout splits, using the eval_loaders of EVAL_CONFIG:
#   sbatch --export=SWEEP_ID=<entity>/<project>/<id>,EVAL_CONFIG=configs/segmentation/prithvi_flood.yaml slurm/eval_sweep_best.slurm
# To queue it behind the sweep's job array, add: --dependency=afterany:<array job id>
# To rank several sweeps together, join their IDs with "+" in SWEEP_ID.

: "${SWEEP_ID:?Set SWEEP_ID, e.g. --export=SWEEP_ID=entity/project/abc123,EVAL_CONFIG=...}"
: "${EVAL_CONFIG:?Set EVAL_CONFIG, e.g. configs/segmentation/prithvi_flood.yaml}"

PROJ_DIR="/users/PGS0218/julina/projects/geography/Crop-Damage-Benchmark/"
LOG_DIR="${PROJ_DIR}/data/slurm_logs"
mkdir -p "${LOG_DIR}"
exec > "${LOG_DIR}/eval_best_${SLURM_JOB_ID}.out" 2> "${LOG_DIR}/eval_best_${SLURM_JOB_ID}.err"

cd "${PROJ_DIR}"
module --force purge
module load cuda/12.4.1 miniconda3/24.1.2-py310
source activate lora

RUN_DIR="$(python3 -m crop_damage.utils.best_sweep_run "${SWEEP_ID}")"
echo "Best run of ${SWEEP_ID}: ${RUN_DIR}"

python3 -u -m crop_damage.utils.eval_checkpoint "${RUN_DIR}" "${EVAL_CONFIG}"
