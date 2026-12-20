# Strong-scaling benchmarks

```sh
# Record of the scripts that produced the timings in paper Section 5 and the
# supplement. Not run by default: they ran in Apptainer containers on exclusive
# Discovery nodes, and the Rio Grande inputs are not public.
#
# shale-hills/records and rio-grande/records hold what the jobs wrote and the
# paper reads: paired-runs.csv (one row per run), component-times.csv (timers of
# each run), summary.csv (median, range and speedup per layout) and design.json
# (run order, nodes and core placement). rio-grande/records also holds the grid
# of the managed Rio Grande model: land-grid.csv groups its exchange table by VIC
# cell (location, area, number of groundwater columns) and mesh-detail.csv has
# the groundwater cell edges near Albuquerque, in km from the cell center nearest
# 35.08 N, 106.65 W.
# On Discovery the launchers sat in controlled/ of
# each study folder, next to field/ and the frozen model inputs. They use
# Discovery paths and inputs that are not in this repository.
#
# placement.py gives each MPI process its own physical core and keeps the
# controller, first VIC worker and first MODFLOW worker on the same cores in
# every layout; each run checks the cores its ranks report.
# field/build.py builds each benchmark's VIC library from the framework's CESM
# bridge. For the Rio Grande it also makes VIC write daily states for the
# management code and applies two canopy corrections (field/regional_canopy.c,
# recorded as field/canopy.patch).

# Shale Hills, job 712226: one g4 node, 5 layouts x 5 runs, year 2008, parameters
# of the initial ensemble calibration, steady-flow limits and saturated return off.
# The upward supply limit was computed in the VIC bridge from a table of cell
# aquifer properties (field/build.py), before the limit moved into the coupler.
python3 shale-hills/prepare_payload.py   # freeze inputs for 1, 4 and 8 MODFLOW workers
sbatch controlled/job.sh shale            # campaign.py: records/paired-runs.csv, summary.csv, ...

# Rio Grande, jobs 716280-716282: one node each on g9, g10 and g11, 9 layouts,
# one run of each per node, steady-flow limits on. regional.py stages the managed
# 2010 model from the regional study archive, starting from its December 2009
# states; field/regional_land.py adds irrigation, pumping, routing, wetlands and
# reservoirs through VIC's forcing, state and history files. This code and the
# model inputs are not part of the released framework.
sbatch controlled/pilot.sh                # build the library with the limits; 3-day check
for b in 1 2 3; do sbatch --job-name=r3-b$b controlled/job.sh $b; done
python3 rio-grande/aggregate.py           # summary tables
python3 rio-grande/export_figure_inputs.py rio-grande/records
```
