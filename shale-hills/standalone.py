"""Run the two standalone models that the paper compares with VIC-MF6.

standalone-vic  the VIC image driver with its own ARNO baseflow and the six
                parameters fitted to streamflow alone (inputs/standalone/vic.json)
standalone-mf6  native MODFLOW 6 on the same two-layer grid, driven by the ARNO
                baseflow of standalone VIC as recharge, with the six parameters
                fitted to wells W1 and W2 alone (inputs/standalone/mf6.json)

Both are built from the coupled inputs in inputs/ and run from 1 January 2008
to 3 June 2012, like return-on. MODFLOW 6 does not feed back to VIC. Each run
is written to results/CASE with:
  three-hour.csv  catchment fluxes in mm per 3 h window (UTC window ends)
  daily.csv       outlet flow (Flow) and the same fluxes in mm/day on fixed EST
                  days, complete days only; for MF6 also the depths (m) at the
                  three wells of well_mapping.csv, under its names (wells W1
                  and W2 of the paper are W2 and W3; W1 is the excluded well)
  balance.json    largest water balance errors
standalone-vic also gets soil-layer3-daily.csv, the daily mean volumetric
water content of VIC soil layer 3 (0.3-0.6 m) in each of the 625 cells.

Usage: python3 standalone.py
Needs VIC_EXECUTABLE (the VIC image driver, vic_image.exe) and MF6_EXECUTABLE.
"""
import json
import os
import shutil
import subprocess
import sys

import flopy
import netCDF4 as nc
import numpy as np
import pandas as pd

from extract import AREA, GEOMETRY, HERE, INPUTS, complete_daily_state, daily_windows
from prepare import check_inputs

DAYS = 1617  # 1 January 2008 to 4 June 2012 UTC; the last EST day is 3 June
VIC_FLUXES = ["PREC", "EVAP", "RUNOFF", "BASEFLOW"]
# MODFLOW 6 budget terms in mf6/budget.csv
MF6_FLUXES = {"RECHARGE": "RCHA(RECHARGE)", "CHANNEL": "DRN(CHANNEL)", "SEEPAGE": "DRN(SEEPAGE)",
              "DEEP_EXIT": "DRN(DEEP_EXIT)", "STO-SS": "STO-SS(STORAGE)", "STO-SY": "STO-SY(STORAGE)"}


def window_ends():
    return pd.date_range("2008-01-01 03:00", periods=DAYS * 8, freq="3h")


def run(command, folder, log, env=None):
    with log.open("w") as stream:
        subprocess.run(command, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def stage_vic(case):
    """The coupled VIC set-up with the standalone parameters and output fields."""
    p = json.loads((INPUTS / "standalone/vic.json").read_text())
    new, old = p["selected"], p["coupled"]
    case.mkdir(parents=True)
    shutil.copyfile(INPUTS / "parameters.nc", case / "parameters.nc")
    with nc.Dataset(case / "parameters.nc", "r+") as f:
        for name in ["Ds", "Dsmax", "Ws", "infilt"]:
            f[name][:] = new[name]
        # Ksat and rmin in inputs/parameters.nc carry the coupled scale factors.
        f["Ksat"][:] *= new["soil_k_scale"] / old["soil_k_scale"]
        f["rmin"][:] *= new["rmin_scale"] / old["rmin_scale"]
    text = (INPUTS / "global.txt").read_text().replace("@INPUTS@/parameters.nc", str(case / "parameters.nc"))
    text = text.replace("@INPUTS@", str(INPUTS)).replace("@RUN@", str(case)).replace("@NRECS@", str(DAYS * 24))
    lines = [line for line in text.splitlines() if not line.startswith("OUTVAR")]
    lines += [f"OUTVAR OUT_{name} %.10g OUT_TYPE_DOUBLE 1"
              for name in VIC_FLUXES + ["GW_EXCHANGE", "WATER_ERROR", "SOIL_MOIST"]]
    (case / "global.txt").write_text("\n".join(lines) + "\n")


def extract_vic(case):
    with nc.Dataset(next(case.glob("hydro*.nc"))) as ds:
        origin = nc.date2num(pd.Timestamp("2008-01-01").to_pydatetime(), ds["time"].units, ds["time"].calendar)
        np.testing.assert_allclose(ds["time_bnds"][:, 1] - origin, np.arange(1, DAYS * 8 + 1) / 8, rtol=0, atol=1e-8)
        assert not np.asarray(ds["OUT_GW_EXCHANGE"][:]).any()
        error = float(np.abs(ds["OUT_WATER_ERROR"][:]).max())
        t = pd.DataFrame({name: np.asarray(ds["OUT_" + name][:, 0, :]) @ (AREA / AREA.sum()) for name in VIC_FLUXES},
                         index=window_ends())
        layer3 = np.asarray(ds["OUT_SOIL_MOIST"][:, 2, 0, :]) / 300  # layer 3 is 300 mm thick
    t["outlet"] = t.RUNOFF + t.BASEFLOW
    t.to_csv(case / "three-hour.csv", index_label="end_UTC")
    _, daily, full = daily_windows(t, 3)
    daily = daily.rename(columns={"outlet": "Flow"})[["Flow"] + VIC_FLUXES]
    daily.loc[full].to_csv(case / "daily.csv", index_label="date_EST")
    # VIC writes soil moisture at the end of each window. As for VIC-MF6 in the
    # paper, a day's mean is that of the eight windows ending in it.
    soil = pd.DataFrame(layer3, index=t.index - pd.Timedelta(hours=5, nanoseconds=1),
                        columns=np.arange(1, len(AREA) + 1)).resample("D")
    soil.mean()[soil.size().eq(8)].to_csv(case / "soil-layer3-daily.csv", index_label="date_EST")
    balance = dict(windows=len(t), max_vic_error_mm=error)
    (case / "balance.json").write_text(json.dumps(balance, indent=2) + "\n")
    print(case.name, json.dumps(balance))


def stage_mf6(case, vic):
    """The study's native MODFLOW 6 deck, with VIC baseflow as recharge."""
    p = json.loads((INPUTS / "standalone/mf6.json").read_text())
    new, old = p["selected"], p["coupled"]
    g, n, steps = GEOMETRY, len(AREA), DAYS * 8
    # Upper-layer conductivities and channel conductances in the coupled inputs
    # carry the coupled scale factors.
    k, k33, sy = g["gw_k"].copy(), g["gw_k33"].copy(), g["gw_sy"].copy()
    k[0] *= new["gw_k_scale"] / old["gw_k_scale"]
    k33[0] *= new["gw_kv_scale"] / old["gw_kv_scale"]
    sy[0], sy[1] = new["sy"], new["bedrock_sy"]
    block = (INPUTS / "mf6/channel.drn").read_text().split("BEGIN period  1")[1].split("END period")[0]
    channel = [((0, int(cell) - 1), elevation, conductance * new["drain_scale"] / old["drain_scale"])
               for _, cell, elevation, conductance in np.loadtxt(block.strip().splitlines())]
    sim = flopy.mf6.MFSimulation(sim_name="standalone", sim_ws=case / "mf6", verbosity_level=0)
    sim.simulation_data.float_precision = 17
    flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=steps, perioddata=[(0.125, 1, 1.0)] * steps)
    flopy.mf6.ModflowIms(sim, complexity="COMPLEX", outer_maximum=200, inner_maximum=300, outer_dvclose=1e-6,
                         inner_dvclose=1e-7, rcloserecord=1e-6, linear_acceleration="BICGSTAB",
                         backtracking_number=20, backtracking_tolerance=1.05, backtracking_reduction_factor=0.7)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="FLOW", newtonoptions="UNDER_RELAXATION")
    vertices = [(i, *row[1:3]) for i, row in enumerate(g["nodes"])]
    cells = [(i, *g["centers"][i], 3, *g["tri"][i]) for i in range(n)]
    flopy.mf6.ModflowGwfdisv(gwf, nlay=2, ncpl=n, nvert=len(vertices), vertices=vertices, cell2d=cells,
                             top=g["interface"], botm=g["gw_botm"], length_units="METERS")
    flopy.mf6.ModflowGwfic(gwf, strt=g["initial_layer_heads"])
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=k, k33=k33)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=1, ss=g["gw_ss"], sy=sy, transient={0: True})
    flopy.mf6.ModflowGwfdrn(gwf, pname="CHANNEL", filename="channel.drn", stress_period_data=channel)
    flopy.mf6.ModflowGwfdrn(gwf, pname="SEEPAGE", filename="seepage.drn",
                            stress_period_data=[((0, i), g["top"][i], g["area"][i] * 100.0) for i in range(n)])
    flopy.mf6.ModflowGwfdrn(gwf, pname="DEEP_EXIT", filename="deep_exit.drn", stress_period_data=[
        ((1, i), g["gw_botm"][1, i], k33[1, i] * g["area"][i] / new["deep_resistance_length_m"]) for i in range(n)])
    flopy.mf6.ModflowGwfrcha(gwf, pname="RECHARGE", filename="recharge.rcha", recharge=0.0)
    # The budget goes to a CSV file; the empty period block stops MF6 printing
    # heads to the listing file at every 3 h step.
    flopy.mf6.ModflowGwfoc(gwf, budgetcsv_filerecord="budget.csv", printrecord={0: []})
    wells = pd.read_csv(INPUTS / "well_mapping.csv")
    flopy.mf6.ModflowUtlobs(gwf, continuous={"heads.csv": [
        (f"{w.well}_{layer + 1}", "HEAD", (layer, w.cell - 1)) for w in wells.itertuples() for layer in (0, 1)]})
    sim.write_simulation(silent=True)
    # Replace the placeholder recharge by the ARNO baseflow of each 3 h window,
    # converted from mm per window to m/day.
    with nc.Dataset(next(vic.glob("hydro*.nc"))) as ds:
        baseflow = np.asarray(ds["OUT_BASEFLOW"][:, 0, :])
    with (case / "mf6/recharge.rcha").open("w") as f:
        f.write("BEGIN OPTIONS\n  READASARRAYS\n  FIXED_CELL\nEND OPTIONS\n")
        for i, mm in enumerate(baseflow, 1):
            f.write(f"BEGIN PERIOD {i}\n  RECHARGE\n    INTERNAL FACTOR 1.0\n")
            np.savetxt(f, np.maximum(mm, 0)[None, :] * 0.001 / 0.125, fmt="%.17g")
            f.write("END PERIOD\n")


def extract_mf6(case, vic):
    assert "Normal termination of simulation" in (case / "mf6.log").read_text()
    b = pd.read_csv(case / "mf6/budget.csv")
    np.testing.assert_allclose(b.time, np.arange(1, DAYS * 8 + 1) / 8, rtol=0, atol=1e-9)
    t = pd.DataFrame(index=window_ends())
    mm = 1000 / AREA.sum() / 8  # m3/day over a 3 h window to catchment mm
    # As in extract.py, outflows and storage gains are positive; so is recharge.
    for name, term in MF6_FLUXES.items():
        t[name] = (b[term + "_OUT"] - b[term + "_IN"]).to_numpy() * mm
    t["RECHARGE"] *= -1
    land = pd.read_csv(vic / "three-hour.csv", index_col=0)
    np.testing.assert_allclose(t.RECHARGE, land.BASEFLOW, rtol=1e-9, atol=1e-12)
    outflows = list(MF6_FLUXES)[1:]
    residual = t.RECHARGE - t[outflows].sum(axis=1)
    t["RUNOFF"] = land.RUNOFF.to_numpy()
    t["outlet"] = t.RUNOFF + t.CHANNEL + t.SEEPAGE
    heads = pd.read_csv(case / "mf6/heads.csv")
    wells = pd.read_csv(INPUTS / "well_mapping.csv").set_index("well")
    # Depth below the well reference to the head of the uppermost wet layer, as in extract.py.
    for label, row in wells.iterrows():
        c = row.cell - 1
        h = heads[[f"{label}_1", f"{label}_2"]].to_numpy()
        wet = np.minimum(h, GEOMETRY["gw_layer_tops"][:, c]) - GEOMETRY["gw_botm"][:, c] > 1e-4
        t[label] = np.where(wet.any(axis=1), row.depth_reference_m - h[np.arange(len(h)), wet.argmax(axis=1)], np.nan)
    t.to_csv(case / "three-hour.csv", index_label="end_UTC")
    hourly, daily, full = daily_windows(t[["outlet", "RUNOFF", *MF6_FLUXES]], 3)
    daily = daily.rename(columns={"outlet": "Flow"})
    for well in wells.index:
        daily[well] = complete_daily_state(t[well].to_numpy(), 3, hourly.index)
    daily.loc[full].to_csv(case / "daily.csv", index_label="date_EST")
    balance = dict(windows=len(t), max_gw_residual_mm=float(residual.abs().max()),
                   max_percent_discrepancy=float(b.PERCENT_DIFFERENCE.abs().max()))
    (case / "balance.json").write_text(json.dumps(balance, indent=2) + "\n")
    print(case.name, json.dumps(balance))


if __name__ == "__main__":
    check_inputs()
    vic, mf6 = HERE / "results/standalone-vic", HERE / "results/standalone-mf6"
    for case in (vic, mf6):
        if case.exists():
            sys.exit(f"{case} exists; remove it to run again")
    stage_vic(vic)
    # Without the VIC_GW_* coupling variables VIC uses its own ARNO baseflow.
    # One thread, as in the original runs.
    env = {k: v for k, v in os.environ.items() if not k.startswith("VIC_GW_")}
    env["OMP_NUM_THREADS"] = "1"
    run([os.environ["VIC_EXECUTABLE"], "-g", "global.txt"], vic, vic / "vic.log", env)
    extract_vic(vic)
    stage_mf6(mf6, vic)
    run([os.environ["MF6_EXECUTABLE"]], mf6 / "mf6", mf6 / "mf6.log")
    extract_mf6(mf6, vic)
