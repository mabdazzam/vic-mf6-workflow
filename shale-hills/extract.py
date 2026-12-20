"""Reduce a finished Shale Hills run to catchment fluxes and two well depths.

Reads the MODFLOW 6 budget and head files and the VIC output of results/CASE
and writes, in the same folder:
  three-hour.csv  catchment fluxes in mm per 3 h window (UTC window ends)
  daily.csv       outlet flow (mm/day) and depths at wells W1 and W2 (m) on
                  fixed EST days, complete days only
  balance.json    largest groundwater, API and VIC water balance errors
Wells W1 and W2 of the paper are W2 and W3 in well_mapping.csv; daily.csv
keeps the mapping names.

Usage: python3 extract.py CASE [CASE ...]
"""
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import netCDF4 as nc
import numpy as np
import pandas as pd
from flopy.utils import CellBudgetFile

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
GEOMETRY = np.load(INPUTS / "geometry.npz")
AREA = GEOMETRY["area"]


def daily_windows(d, hours):
    """Spread each window evenly over its hours and sum fixed EST (UTC-5) days."""
    hourly = d.loc[d.index.repeat(hours)].copy()
    hourly.index = pd.DatetimeIndex([t - pd.Timedelta(hours=hours - i + 5) for t in d.index for i in range(hours)])
    hourly = hourly / hours
    full_day = hourly.resample("D").size().eq(24)
    return hourly, hourly.resample("D").sum(), full_day


def complete_daily_state(values, hours, index):
    series = pd.Series(np.repeat(values, hours), index=index)
    # A day with a dry well column has no daily mean.
    return series.resample("D").mean().where(series.resample("D").count().eq(24))


def extract(path, out=None):
    path = Path(path)
    out = Path(out) if out else path
    out.mkdir(parents=True, exist_ok=True)
    periods = json.loads((path / "output/diagnostics/run_summary.json").read_text())["windows"]
    ends = pd.date_range("2008-01-01 03:00", periods=periods, freq="3h")
    expected = np.arange(1, periods + 1) / 8
    cbc = path / "mf6/flow.cbc"
    stride, remainder = divmod(cbc.stat().st_size, periods)
    assert remainder == 0
    mem = np.memmap(cbc, dtype="u1", mode="r")
    t = pd.DataFrame(index=ends)
    # Every period has the same record layout. Read it from FloPy once and
    # check the header of every period and package before using the arrays.
    with NamedTemporaryFile() as f:
        f.write(mem[:stride])
        f.flush()
        with CellBudgetFile(f.name, precision="double") as probe:
            for i, h in enumerate(probe.recordarray):
                key = (h["paknam2"].strip() or h["text"].strip()).decode()
                if key == "FLOW-JA-FACE":
                    continue
                pos = probe.iposheader[i]

                def header(offset, dtype):
                    return np.ndarray((periods,), dtype, buffer=mem, offset=pos + offset, strides=(stride,))

                np.testing.assert_array_equal(header(56, "<f8"), expected)
                assert (header(8, "S16") == h["text"]).all()
                record = probe.get_record(i).ravel()
                end = probe.iposheader[i + 1] if i + 1 < len(probe.recordarray) else stride
                data = np.ndarray((periods, record.size), record.dtype, buffer=mem,
                                  offset=end - record.nbytes, strides=(stride, record.itemsize))
                if record.dtype.names:
                    assert (header(112, "S16") == h["paknam2"]).all()
                    data = data["q"]
                factor = 1000 / AREA.sum() / 8
                if key == "EXCHANGE":
                    t["down"] = np.maximum(data, 0).sum(axis=1) * factor
                    t["up"] = -np.minimum(data, 0).sum(axis=1) * factor
                else:
                    t[key] = -data.sum(axis=1) * factor
    with nc.Dataset(next((path / "output/vic/outputs").glob("hydro*.nc"))) as ds:
        origin = nc.date2num(pd.Timestamp("2008-01-01").to_pydatetime(), ds["time"].units, ds["time"].calendar)
        np.testing.assert_allclose(ds["time_bnds"][:, 1] - origin, expected, rtol=0, atol=1e-8)
        for name in ["RUNOFF", "GW_EXCHANGE", "PREC", "EVAP"]:
            t[name] = np.asarray(ds["OUT_" + name][:, 0, :]) @ (AREA / AREA.sum())
    np.testing.assert_allclose(t.GW_EXCHANGE, t.down - t.up, atol=1e-7)
    residual = t.GW_EXCHANGE - t[["STO-SY", "STO-SS", "DEEP_EXIT", "CHANNEL", "SEEPAGE"]].sum(axis=1)
    assert residual.abs().max() < 1e-6
    t["outlet"] = t.RUNOFF + t.CHANNEL + t.SEEPAGE
    dtype = np.dtype([("step", "<i4"), ("per", "<i4"), ("pt", "<f8"), ("time", "<f8"), ("s", "S16"),
                      ("nx", "<i4"), ("ny", "<i4"), ("l", "<i4"), ("h", "<f8", (len(AREA),))])
    heads = np.memmap(path / "mf6/flow.hds", mode="r", dtype=dtype).reshape(periods, 2)
    np.testing.assert_array_equal(heads["time"][:, 0], expected)
    wells = pd.read_csv(INPUTS / "well_mapping.csv").set_index("well")
    for label, row in wells.loc[["W2", "W3"]].iterrows():
        c = row.cell - 1
        h = heads["h"][:, :, c]
        wet = np.minimum(h, GEOMETRY["gw_layer_tops"][:, c]) - GEOMETRY["gw_botm"][:, c] > 1e-4
        t[label] = np.where(wet.any(axis=1), row.depth_reference_m - h[np.arange(periods), wet.argmax(axis=1)], np.nan)
    hourly, daily, full = daily_windows(pd.DataFrame({"outlet": t.outlet}), 3)
    d = pd.DataFrame({"Flow": daily.outlet})
    for well in ["W2", "W3"]:
        d[well] = complete_daily_state(t[well].to_numpy(), 3, hourly.index)
    d.loc[full].to_csv(out / "daily.csv", index_label="date_EST")
    t.to_csv(out / "three-hour.csv", index_label="end_UTC")
    windows = pd.read_csv(path / "output/diagnostics/coupling_windows.csv")
    balance = dict(windows=periods, max_gw_residual_mm=float(residual.abs().max()),
                   max_api_error_m3=float(windows.net_api_error_m3.abs().max()),
                   max_vic_error_mm=float(windows.maximum_vic_water_error_mm.max()))
    (out / "balance.json").write_text(json.dumps(balance, indent=2) + "\n")
    print(path.name, json.dumps(balance))


if __name__ == "__main__":
    for case in sys.argv[1:]:
        extract(HERE / "results" / case)
