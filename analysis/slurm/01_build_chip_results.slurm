#!/bin/bash

#SBATCH --job-name=chip_results
#SBATCH --account=PGS0413
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -Eeuo pipefail

## USAGE:: sbatch analysis/slurm/01_build_chip_results.slurm      (from the repo root)
# CPU only. Builds analysis/data/chip_results.parquet from saved rasters, labels and manifests.

PROJ_DIR="/users/PGS0218/julina/projects/geography/Crop-Damage-Benchmark"
LOG_DIR="${PROJ_DIR}/data/slurm_logs"
mkdir -p "${LOG_DIR}"
exec > "${LOG_DIR}/chip_results_${SLURM_JOB_ID}.out" 2> "${LOG_DIR}/chip_results_${SLURM_JOB_ID}.err"

cd "${PROJ_DIR}"
module --force purge
module load miniconda3/24.1.2-py310
source activate lora

python3 -u analysis/01_build_chip_results.py
