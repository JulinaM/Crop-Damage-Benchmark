#!/bin/bash

#SBATCH --job-name=TM_sweep
#SBATCH --account=PGS0413
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --array=0-11%4
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -Eeuo pipefail

## USAGE::
# 1) On a login node: wandb sweep sweeps/terramind_flood.yaml   -> prints SWEEP_ID
# 2) sbatch --export=SWEEP_ID=<entity>/<project>/<id> slurm/sweep_agent.slurm
# Each array task runs exactly one trial; %4 = four trials at a time.

# cd /users/PGS0218/julina/projects/geography/Crop-Damage-Benchmark
# module load miniconda3/24.1.2-py310 && source activate lora
# wandb sweep sweeps/terramind_flood.yaml        # prints the sweep ID
# sbatch --export=SWEEP_ID=julinam-kent-state-university/Crop-Damage-Benchmark/<id> slurm/sweep_agent.slurm

: "${SWEEP_ID:?Set SWEEP_ID, e.g. sbatch --export=SWEEP_ID=entity/project/abc123 slurm/sweep_agent.slurm}"

PROJ_DIR="/users/PGS0218/julina/projects/geography/Crop-Damage-Benchmark/"
LOG_DIR="${PROJ_DIR}/data/slurm_logs"
mkdir -p "${LOG_DIR}"
exec > "${LOG_DIR}/sweep_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" 2> "${LOG_DIR}/sweep_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"

cd "${PROJ_DIR}"
module --force purge
module load cuda/12.4.1 miniconda3/24.1.2-py310
source activate lora

export HYDRA_FULL_ERROR=1

wandb agent --count 1 "${SWEEP_ID}"
