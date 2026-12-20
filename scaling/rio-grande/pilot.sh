#!/bin/sh
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --constraint=xeon-gold-5218&v100-32g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=60
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log
# Build libvic_rio2010.so with the bounds, then run 3 days of v1/m4 with the bounds on and off.
set -eu
root=/scratch/abdazzam/vicmf6-scaling-r3
base=/scratch/abdazzam/vicmf6-rio-grande
image="$base/hpc-v1/runtime/regional.sif"
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/r3-$SLURM_JOB_ID"
srun --ntasks=1 --cpus-per-task=60 apptainer exec --bind "$root:$root,$base:$base" "$image" python3 field/build.py rio2010
sha256sum libvic_rio2010.so
for b in physical off; do
    BENCH_EXCHANGE_BOUNDS=$b srun --ntasks=1 --cpus-per-task=60 --cpu-bind=cores apptainer exec --bind "$root:$root,$base:$base" "$image" python3 controlled/regional.py 1 4 3 1
done
