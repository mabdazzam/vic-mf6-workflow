#!/bin/sh
# Run one staged case: sh run.sh CASE  (stage it first with prepare.py).
# The launch has one controller and one MODFLOW 6 worker; the controller
# starts two VIC ranks, so four cores are used.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case=${1:?usage: sh run.sh CASE}
src=${VICMF6_SRC:-$here/../../vic-mf6/src}
export PYTHONPATH="$src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$here/results/$case"
exec ${MPIEXEC:-mpiexec --bind-to none} -n 2 python3 -B -m vicmf6.cli run -c config.yml > run.log 2>&1
