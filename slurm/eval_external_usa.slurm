#!/bin/bash

#SBATCH --job-name=eval_usa
#SBATCH --account=PGS0413
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -Eeuo pipefail

## USAGE:: sbatch slurm/eval_external_usa.slurm
# Scores the selected Flood run of each encoder on the Sen1Floods11 USA chips
# (results in <run>/external_usa/). Package them first with
# dataset_construction/package_control_chips.py.

PROJ_DIR="/users/PGS0218/julina/projects/geography/Crop-Damage-Benchmark/"
LOG_DIR="${PROJ_DIR}/data/slurm_logs"
mkdir -p "${LOG_DIR}"
exec > "${LOG_DIR}/eval_usa_${SLURM_JOB_ID}.out" 2> "${LOG_DIR}/eval_usa_${SLURM_JOB_ID}.err"

cd "${PROJ_DIR}"
module --force purge
module load cuda/12.4.1 miniconda3/24.1.2-py310
source activate lora

for pattern in unet_flood/*rx7ao3te* terramind_flood_bandfix/*wx9bdmmr* croma_flood_bandfix/*3fzhtojh* \
               prithvi100_flood/*sye3213j* prithvi_flood/*a06nmk23* dofa_flood/*764rdh7u*; do
  for run_dir in data/experiments/sweeps/${pattern}; do
    echo ">> ${run_dir}"
    python3 -u -m crop_damage.utils.eval_checkpoint "${run_dir}" configs/dataset/control_usa.yaml
  done
done
