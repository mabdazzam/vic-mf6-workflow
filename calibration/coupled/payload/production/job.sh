#!/bin/bash
#SBATCH --job-name=shale-two-well-production
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1-4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/abdazzam/shale-hills-ies-v1/two-well-v1/production/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 /scratch/abdazzam/shale-hills-ies-v1/two-well-v1/runner.py manager /scratch/abdazzam/shale-hills-ies-v1/two-well-v1/production
