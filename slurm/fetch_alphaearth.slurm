#!/bin/bash

#SBATCH --job-name=AE_fetch
#SBATCH --account=PGS0413
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -Eeuo pipefail

## USAGE::
# One-time setup on a login node: earthengine authenticate
# sbatch --export=GEE_PROJECT=<gcp-project-id> slurm/fetch_alphaearth.slurm
# Smoke test:   sbatch --export=GEE_PROJECT=<id>,LIMIT=4 slurm/fetch_alphaearth.slurm
# Burnt chips:  sbatch --export=GEE_PROJECT=<id>,HAZARD=Burnt slurm/fetch_alphaearth.slurm
# Safe to resubmit: chip-years already on disk are skipped.

: "${GEE_PROJECT:?Set GEE_PROJECT, e.g. sbatch --export=GEE_PROJECT=my-project slurm/fetch_alphaearth.slurm}"
HAZARD="${HAZARD:-Flooded}"
LIMIT="${LIMIT:-}"

PROJ_DIR="/users/PGS0218/julina/projects/geography/Crop-Damage-Benchmark/"
LOG_DIR="${PROJ_DIR}/data/slurm_logs"
mkdir -p "${LOG_DIR}"
exec > "${LOG_DIR}/fetch_alphaearth_${HAZARD}_${SLURM_JOB_ID}.out" 2> "${LOG_DIR}/fetch_alphaearth_${HAZARD}_${SLURM_JOB_ID}.err"

cd "${PROJ_DIR}"
module --force purge
module load miniconda3/24.1.2-py310
source activate lora

python3 -u dataset_construction/fetch_alphaearth.py --project "${GEE_PROJECT}" --hazard "${HAZARD}" --workers 8 ${LIMIT:+--limit "${LIMIT}"}
