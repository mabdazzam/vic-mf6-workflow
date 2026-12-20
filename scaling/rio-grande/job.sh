#!/bin/sh
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --constraint=xeon-gold-5218&v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=60
#SBATCH --exclusive
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.log
# Usage: sbatch --job-name=r3-bN controlled/job.sh BLOCK [DAYS]
set -eu
root=/scratch/abdazzam/vicmf6-scaling-r3
base=/scratch/abdazzam/vicmf6-rio-grande
image="$base/hpc-v1/runtime/regional.sif"
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/r3-$SLURM_JOB_ID"
export BENCH_EXCHANGE_BOUNDS=${BENCH_EXCHANGE_BOUNDS:-physical}
exec srun --ntasks=1 --cpus-per-task=60 --cpu-bind=cores apptainer exec --bind "$root:$root,$base:$base" "$image" python3 controlled/block.py "$@"
