# VIC–MF6 paper workflow

```sh
# Tests and simulations reported in the VIC-MF6 paper. Each folder writes its
# outputs to results/ inside it; outputs are not tracked. The figure scripts of
# vic-mf6-paper read these results.

# Get the framework beside this repository and build its VIC library. Build
# MODFLOW 6 as in vic-mf6/bundle/docs/native-build.md.
git clone --recurse-submodules https://github.com/HydroCSLab/vic-mf6.git
git clone https://github.com/HydroCSLab/vic-mf6-workflow.git
cd vic-mf6
sh native/build_cesm.sh bundle/components/vic/vic build/libvic_cesm.so
export VIC_LIBRARY=$PWD/build/libvic_cesm.so
export MF6_LIBRARY=/path/to/libmf6.so
cd ../vic-mf6-workflow

# Python 3.11 or later with the framework's extras and this repository's packages.
# (A container also works: build vic-mf6:manuscript with vic-mf6/bundle/scripts/build-image.sh,
# then run VICMF6_IMAGE=vic-mf6:manuscript ./scripts/build-image.sh.)
pip install -e '../vic-mf6[runtime,preprocess]' -r requirements-workflow.txt

# Analytical exchange test. One soil store and one MODFLOW 6 cell, compared
# with the exact solution at 24, 12, 6, 3 and 1 h intervals. Fails if the
# water balance or first-order convergence check fails. About 1 min.
python3 verification/analytical-exchange/run.py

# Mapping test between rotated, nonmatching grids. Checks the overlap areas,
# volume conservation and head averaging. About 1 min.
python3 verification/mapping/mapping_test.py
```