#!/bin/sh
set -eu
cd "$(dirname "$0")"
project=$(cd ../../../../.. && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export SHALE_AQUIFER="/home/abd/projects/nmhydro/studies/shale_hills/verification/shallow-regolith/moderate/aquifer.txt"
export PYTHONPATH="$project/vic-mf6-submit/src"
export OMPI_MCA_btl=self,tcp OMPI_MCA_btl_tcp_if_include=lo OMPI_MCA_oob_tcp_if_include=lo OMPI_MCA_mpi_yield_when_idle=1
exec mpiexec --host localhost:6 --bind-to none -n 2 python -m vicmf6.cli run -c config.yml
