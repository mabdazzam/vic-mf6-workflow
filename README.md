# VIC–MF6 paper workflow

```sh
# Tests and simulations reported in the VIC-MF6 paper. Each folder writes its
# outputs to results/ inside it; outputs are not tracked.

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
```
