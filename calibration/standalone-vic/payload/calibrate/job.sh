#!/bin/bash
#SBATCH --job-name=sh-arno-calibrate
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/abdazzam/shale-hills-ies-v1/standalone-vic-v1/calibrate/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
apptainer exec --bind /scratch/abdazzam/shale-hills-ies-v1:/scratch/abdazzam/shale-hills-ies-v1 /scratch/abdazzam/shale-hills-ies-v1/runtime/shale.sif python3 /scratch/abdazzam/shale-hills-ies-v1/standalone-vic-v1/standalone_vic.py calibrate /scratch/abdazzam/shale-hills-ies-v1/standalone-vic-v1
