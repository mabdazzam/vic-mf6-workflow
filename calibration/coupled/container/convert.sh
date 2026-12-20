#!/bin/bash
#SBATCH --job-name=shale-runtime
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/abdazzam/shale-hills-ies-v1/logs/runtime-%j.log
set -euo pipefail
cd /scratch/abdazzam/shale-hills-ies-v1/runtime
sha256sum -c shale-ies-20261123.tar.sha256
export APPTAINER_CACHEDIR="$PWD/cache"
export APPTAINER_TMPDIR="$PWD/tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
apptainer build shale.sif docker-archive://shale-ies-20261123.tar
sha256sum shale.sif > shale.sif.sha256
