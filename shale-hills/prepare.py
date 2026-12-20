"""Stage the two Shale Hills simulations reported in the paper.

return-on   coupled run with groundwater return to the soil, 1 January 2008 to
            3 June 2012 (the reported simulation)
return-off  the same model with the upward supply limit set to zero, so no
            groundwater returns to the soil, 2008 to 2011

Both use the calibrated parameters, the steady-flow exchange limits, saturated
return to the surface and a 3 h coupling interval. Each case is written to
results/CASE with its own VIC global file, MODFLOW 6 deck and config.yml.

Usage: python3 prepare.py [CASE ...]
Needs VIC_LIBRARY (libvic_cesm.so from the framework's native/build_cesm.sh)
and MF6_LIBRARY (libmf6.so).
"""
import csv
import hashlib
import os
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
CASES = {
    # case: (upward supply fraction, MF6 time discretization, VIC hourly records)
    "return-on": (0.5, "2008-2012.tdis", 38808),
    "return-off": (0.0, "2008-2011.tdis", 35064),
}
DECK = ["mfsim.nam", "shale_hills.ims", "FLOW.nam", "FLOW.disv", "FLOW.ic", "FLOW.npf",
        "FLOW.sto", "FLOW.api", "FLOW.oc", "channel.drn", "seepage.drn", "deep_exit.drn"]


def check_inputs():
    with (INPUTS / "manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            digest = hashlib.sha256((INPUTS / row["file"]).read_bytes()).hexdigest()
            if digest != row["sha256"]:
                sys.exit(f"inputs/{row['file']} does not match inputs/manifest.csv")


def library(name):
    if name not in os.environ:
        sys.exit(f"Set {name}; see the README.")
    path = Path(os.environ[name]).resolve()
    if not path.is_file():
        sys.exit(f"{name}={path} does not exist")
    return str(path)


def stage(case, fraction, tdis, records, vic_library, mf6_library):
    run = HERE / "results" / case
    if run.exists():
        sys.exit(f"{run} exists; remove it to stage {case} again")
    (run / "mf6").mkdir(parents=True)
    for name in DECK:
        shutil.copyfile(INPUTS / "mf6" / name, run / "mf6" / name)
    shutil.copyfile(INPUTS / "mf6" / tdis, run / "mf6/shale_hills.tdis")
    text = (INPUTS / "global.txt").read_text()
    text = text.replace("@INPUTS@", str(INPUTS)).replace("@RUN@", str(run))
    (run / "global.txt").write_text(text.replace("@NRECS@", str(records)))
    config = {
        "coupling": {
            "exchange_bounds": "physical",
            "exchange_conductivity_scale": 0.02472991439530846,
            "exchange_length_m": 0.3,
            "exchange_table": str(INPUTS / "exchange.csv"),
            "head_transform": "pressure_head_from_interface_elevation",
            "interval_days": 0.125,
            "saturated_soil_return": "surface",
            "upward_supply": {"dry_thickness_m": 0.0001, "fraction": fraction},
        },
        "mf6": {"library": mf6_library, "max_solve_iterations": 2000,
                "namefile": str(run / "mf6/mfsim.nam")},
        "run": {"directory": str(run / "output")},
        "vic": {"global_file": str(run / "global.txt"), "library": vic_library,
                "mpi_processes": 2},
    }
    (run / "config.yml").write_text(yaml.safe_dump(config, sort_keys=True))
    print("staged", run)


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    unknown = set(names) - set(CASES)
    if unknown:
        sys.exit(f"unknown case {sorted(unknown)}; choose from {list(CASES)}")
    check_inputs()
    vic_library, mf6_library = library("VIC_LIBRARY"), library("MF6_LIBRARY")
    for name in names:
        stage(name, *CASES[name], vic_library, mf6_library)
