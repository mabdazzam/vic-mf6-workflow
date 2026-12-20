#!/bin/sh
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --hint=nomultithread
set -eu
site=$1
root=$PWD
base=/scratch/abdazzam/vicmf6-rio-grande
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/cesm-controlled-$SLURM_JOB_ID"
case "$site" in
    regional) image="$base/hpc-v1/runtime/regional.sif" ;;
    shale) image=/scratch/abdazzam/shale-hills-ies-v1/runtime/shale.sif ;;
esac
exec srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores apptainer exec --bind "$root:$root,$base:$base" "$image" python3 controlled/campaign.py "$site"
