#!/bin/sh
set -eu
cd "$(dirname "$0")"
project=$(cd ../../../.. && pwd)
export PYTHONPATH="$project/vic-mf6-submit/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export OMPI_MCA_btl=self,tcp OMPI_MCA_btl_tcp_if_include=lo OMPI_MCA_oob_tcp_if_include=lo OMPI_MCA_mpi_yield_when_idle=1
cd "$1"
export SHALE_AQUIFER="$PWD/aquifer.txt"
exec mpiexec --host localhost:4 --bind-to none -n 2 python -m vicmf6.cli run -c config.yml
