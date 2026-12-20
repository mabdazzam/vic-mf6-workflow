#!/bin/bash
#SBATCH --job-name=shale-two-well-gate
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/abdazzam/shale-hills-ies-v1/two-well-v1/gate/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
apptainer exec --bind /scratch/abdazzam/shale-hills-ies-v1:/scratch/abdazzam/shale-hills-ies-v1 /scratch/abdazzam/shale-hills-ies-v1/runtime/shale.sif python3 /scratch/abdazzam/shale-hills-ies-v1/two-well-v1/campaign.py gate /scratch/abdazzam/shale-hills-ies-v1/two-well-v1
