# Shale Hills calibration

```sh
# Record of the three calibrations behind the Shale Hills parameters. Not run
# by default: they ran on the Discovery cluster from the study folders, and the
# job scripts keep those paths. Each folder holds the scripts and settings as
# they ran (payload/), what they wrote (records/) and the code versions
# (versions.json). sources.csv gives the origin and sha256 of every file. The
# run folders (about 12 GB) and the container image are not kept here.
#
# coupled/         VIC-MF6 with the PEST++ iterative ensemble smoother: 80
#                  members, 4 updates, 560 runs. selected_parameters.json is the
#                  parameter set in shale-hills/inputs; refinement/ holds the
#                  storm refinement and the shallow-horizon step that followed.
# standalone-vic/  VIC alone, differential evolution, 6 parameters, 240 runs.
# standalone-mf6/  MODFLOW 6 alone, recharge from the selected standalone VIC
#                  run, the same search.

# Check that the selected parameters are the ones in shale-hills/inputs, and
# replay both differential-evolution searches from their records. Seconds.
python3 calibration/check_inputs.py
python3 calibration/replay_de.py

# Cluster jobs, each from its payload staged at the path in its job.sh:
# sbatch coupled/container/convert.sh                  # container image
# sbatch gate/job.sh; sbatch production/job.sh         # coupled, 64 cores, 46 h
# sbatch gate/job.sh; sbatch calibrate/job.sh          # standalone VIC, 16 cores, 3 h
# sbatch inputs/job.sh; sbatch gate/job.sh; sbatch calibrate/job.sh
#                                                      # standalone MF6, 16 cores, 1 h
# The storm refinement ran on a workstation with the framework:
# refinement/storm-fit/{prepare.py,run.sh,extract.py,score.py}.
```
