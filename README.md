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

# Shale Hills simulations. return-on is the reported run, 2008 to June 2012;
# return-off sets the upward supply to zero, 2008-2011. prepare.py
# checks the inputs against shale-hills/inputs/manifest.csv. Each run takes
# about 50 min on four cores; MPIEXEC sets the launcher. Inputs: VIC domain,
# calibrated parameters and hourly weather (2008-2011 published Shale Hills
# forcing, 2012 NLDAS-2 with PRISM precipitation), the MODFLOW 6 model, the
# overlap table, and the observations and site locations used for scoring.
python3 shale-hills/prepare.py
sh shale-hills/run.sh return-on
sh shale-hills/run.sh return-off

# Standalone VIC and MODFLOW 6, the models the paper compares with VIC-MF6:
# the VIC image driver with its own baseflow, and MODFLOW 6 with that baseflow
# as recharge, each with its own calibrated parameters. About 15 min on one core.
make -C ../vic-mf6/bundle/components/vic/vic/drivers/image LOG_LVL=30
export VIC_EXECUTABLE=$PWD/../vic-mf6/bundle/components/vic/vic/drivers/image/vic_image.exe
export MF6_EXECUTABLE=/path/to/mf6
python3 shale-hills/standalone.py

# Reduce the coupled runs to daily and 3 h series and score them, then write
# the tables behind the paper's Shale Hills figures to shale-hills/results/paper.
python3 shale-hills/extract.py return-on return-off
python3 shale-hills/score.py return-on return-off
python3 shale-hills/export.py

# Calibration and the strong-scaling benchmarks ran on the Discovery cluster
# and are not run by default; calibration/README.md and scaling/README.md list
# their commands. Their records are tracked. These checks take seconds: the
# calibrated parameters are the ones in the inputs, and both standalone
# searches replay from their records.
python3 calibration/check_inputs.py
python3 calibration/replay_de.py
```
