"""Write the series and tables behind the paper's Shale Hills figures.

Reads the finished runs in results/ (return-on and return-off after extract.py,
standalone-vic and standalone-mf6 after standalone.py) and the observation and
site inputs, and writes CSV files to results/paper/. The figure scripts of
vic-mf6-paper read only these files.

Model names in the files: "Final coupled model" is VIC-MF6 with return on,
"Standalone VIC" and "Standalone MF6" are the separately calibrated models.
Wells W1 and W2 of the paper are W2 and W3 here, as in well_mapping.csv.

Usage: python3 export.py
"""
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
RESULTS = HERE / "results"
OUT = RESULTS / "paper"
G = np.load(INPUTS / "geometry.npz")
AREA = G["area"]
WEIGHTS = AREA / AREA.sum()
WINDOWS = 11688  # three-hour windows, 2008-01-01 03:00 to 2012-01-01 00:00 UTC
END_UTC = pd.date_range("2008-01-01 03:00", periods=WINDOWS, freq="3h")
MONTH = (END_UTC - pd.Timedelta(seconds=1)).to_period("M")
YEAR = MONTH.year
FLUXES = ["PREC", "EVAP", "RUNOFF", "CHANNEL", "SEEPAGE", "DEEP_EXIT", "up", "down", "outlet", "STO-SS", "STO-SY"]
COUPLED = "Final coupled model"


class Run:
    """One coupled run: three-hour and daily series, VIC history and MF6 heads."""

    def __init__(self, case):
        path = RESULTS / case
        t = pd.read_csv(path / "three-hour.csv", index_col=0, parse_dates=True)
        assert (t.index[:WINDOWS] == END_UTC).all()
        self.t = t.iloc[:WINDOWS].copy()
        self.all_windows = t
        self.daily = pd.read_csv(path / "daily.csv", index_col=0, parse_dates=True)
        self.history = next((path / "output/vic/outputs").glob("hydro*.nc"))
        dtype = np.dtype([("step", "<i4"), ("per", "<i4"), ("pt", "<f8"), ("time", "<f8"), ("name", "S16"),
                          ("nx", "<i4"), ("ny", "<i4"), ("layer", "<i4"), ("h", "<f8", (len(AREA),))])
        heads = np.memmap(path / "mf6/flow.hds", dtype=dtype, mode="r").reshape(len(t), 2)
        heads = np.asarray(heads["h"][:WINDOWS])
        # head of the uppermost layer that holds water
        wet = np.minimum(heads, G["gw_layer_tops"]) - G["gw_botm"] > 1e-4
        top = np.take_along_axis(heads, wet.argmax(axis=1)[:, None, :], axis=1)[:, 0, :]
        self.water_table = np.where(wet.any(axis=1), top, np.nan)

    def vic(self, name, layer=None):
        with nc.Dataset(self.history) as ds:
            v = ds["OUT_" + name]
            return np.asarray(v[:WINDOWS, 0, :] if layer is None else v[:WINDOWS, layer, 0, :])

    def layer3_daily(self):
        """Daily mean water content of the 0.3-0.6 m soil layer on fixed EST days."""
        with nc.Dataset(self.history) as ds:
            ends = nc.num2date(ds["time_bnds"][:, 1], ds["time"].units, ds["time"].calendar,
                               only_use_cftime_datetimes=False)
            layer = np.asarray(ds["OUT_SOIL_MOIST"][:, 2, 0, :]) / 300
        dates = pd.DatetimeIndex(ends) - pd.Timedelta(hours=5, nanoseconds=1)
        return pd.DataFrame(layer, index=dates, columns=np.arange(1, len(AREA) + 1)).resample("D").mean()


def hourly_daily(t, columns):
    """Spread each three-hour window evenly over its hours and sum complete fixed-EST days."""
    hours = pd.date_range(t.index[0] - pd.Timedelta(hours=8), periods=3 * len(t), freq="h")
    hourly = pd.DataFrame(np.repeat(t[columns].to_numpy() / 3, 3, axis=0), index=hours, columns=columns)
    complete = pd.Series(1, index=hours).resample("D").size().eq(24)
    return hourly.resample("D").sum()[complete]


def layered(path, name):
    """Both layers of a LAYERED INTERNAL array of a MODFLOW 6 griddata block."""
    words = path.read_text().split()
    i, n, layers = words.index(name) + 2, len(AREA), []
    for _ in range(2):
        assert words[i:i + 2] == ["INTERNAL", "FACTOR"]
        layers.append(float(words[i + 2]) * np.array(words[i + 3:i + 3 + n], float))
        i += 3 + n
    return layers


def write_site():
    """Mesh, wells, gauge, river and mapped model inputs."""
    nodes = pd.DataFrame(G["nodes"], columns=["node", "x_m", "y_m", "zmin_m", "zmax_m"]).astype({"node": int})
    nodes.to_csv(OUT / "mesh_nodes.csv", index=False)
    cells = pd.DataFrame(dict(cell=np.arange(1, len(AREA) + 1)))
    cells[["node_1", "node_2", "node_3"]] = G["tri"] + 1
    cells["area_m2"], cells["land_surface_m"], cells["soil_base_m"] = AREA, G["top"], G["interface"]
    cells["upper_layer_bottom_m"], cells["lower_layer_bottom_m"] = G["gw_botm"]
    cells.to_csv(OUT / "mesh_cells.csv", index=False)
    for name in ["wells", "gauge", "river", "soil-probes"]:
        pd.read_csv(INPUTS / "site" / f"{name}.csv").to_csv(OUT / f"{name}.csv", index=False)
    maps = pd.read_csv(INPUTS / "site/soil-classes.csv")
    assert (maps.cell == cells.cell).all()
    maps["source_base_depth_m"] = G["top"] - G["gw_botm"][0]
    maps["upper_Kh_m_day"] = layered(INPUTS / "mf6/FLOW.npf", "k")[0]
    maps["upper_Kv_m_day"] = layered(INPUTS / "mf6/FLOW.npf", "k33")[0]
    maps.to_csv(OUT / "input-maps.csv", index=False)


def series():
    """Daily model series on fixed EST days, keyed by model name."""
    runs = {COUPLED: RESULTS / "return-on/daily.csv", "Standalone VIC": RESULTS / "standalone-vic/daily.csv",
            "Standalone MF6": RESULTS / "standalone-mf6/daily.csv"}
    return {model: pd.read_csv(path, index_col=0, parse_dates=True) for model, path in runs.items() if path.exists()}


def paired(obs, models, start, end):
    """Observed values and each model's value on the same days, in long format."""
    rows = []
    for variable in ["Flow", "W2", "W3"]:
        o = obs.loc[start:end, variable].dropna()
        rows.append(pd.DataFrame(dict(date_EST=o.index, model="Observed", value=o.to_numpy(), variable=variable)))
        for model, d in models.items():
            if variable in d:
                s = d[variable].reindex(o.index)
                assert s.notna().all(), f"{model} {variable}: missing days"
                rows.append(pd.DataFrame(dict(date_EST=o.index, model=model, value=s.to_numpy(), variable=variable)))
    frame = pd.concat(rows, ignore_index=True)
    frame["year"] = frame.date_EST.dt.year
    return frame[["date_EST", "model", "value", "year", "variable"]]


def write_series(on, off):
    obs = pd.read_csv(INPUTS / "observations/daily.csv", index_col=0, parse_dates=True)
    models = series()
    paired(obs, models, "2009", "2011").to_csv(OUT / "paired_observations.csv", index=False)
    paired(obs, models, "2012-01-01", "2012-06-03").to_csv(OUT / "paired-2012.csv", index=False)
    full = []
    for model, d in models.items():
        for variable in ["Flow", "W2", "W3"]:
            if variable in d:
                v = d.loc["2009":"2011", variable].dropna()
                full.append(pd.DataFrame(dict(date_EST=v.index, model=model, variable=variable, value=v.to_numpy())))
    pd.concat(full).to_csv(OUT / "daily-2009-2011.csv", index=False)
    frames = []
    for label, r in (("enabled", on), ("disabled", off)):
        frame = hourly_daily(r.t, ["PREC", "EVAP", "RUNOFF", "CHANNEL", "SEEPAGE", "DEEP_EXIT", "up", "down", "outlet"]).loc["2009":"2011"]
        np.testing.assert_allclose(frame.outlet, r.daily.Flow.loc[frame.index], rtol=1e-9, atol=1e-9)
        frame["W1_depth_m"] = r.daily.W2.loc[frame.index]
        frame["W2_depth_m"] = r.daily.W3.loc[frame.index]
        frame.insert(0, "case", label)
        frames.append(frame)
    pd.concat(frames).to_csv(OUT / "return-daily.csv", index_label="date_EST")


def write_budgets(on, off):
    """Budgets and cell maps with return on and off, and the 2009-2010 budget of the reported run."""
    annual_rows, monthly_rows, cell_rows = [], [], []
    for label, r in (("enabled", on), ("disabled", off)):
        soil = sum(r.vic("SOIL_MOIST", k) for k in range(3))
        total_soil = soil @ WEIGHTS
        for year in (2009, 2010, 2011):
            idx = np.flatnonzero(YEAR == year)
            flux = r.t.iloc[idx][FLUXES].sum()
            np.testing.assert_allclose(flux.outlet, flux.RUNOFF + flux.CHANNEL + flux.SEEPAGE)
            annual_rows.append(dict(case=label, year=year, **flux,
                                    soil_storage_change_mm=total_soil[idx[-1]] - total_soil[idx[0] - 1]))
        for month in sorted(set(MONTH)):
            idx = np.flatnonzero(MONTH == month)
            monthly_rows.append(dict(case=label, month=str(month), soil_storage_mm=total_soil[idx].mean(),
                                     **r.t.iloc[idx][["RUNOFF", "CHANNEL", "SEEPAGE", "outlet", "up", "down"]].sum()))
        idx = np.flatnonzero(YEAR == 2011)
        exchange = r.vic("GW_EXCHANGE")
        cell_rows.append(pd.DataFrame(dict(
            case=label, cell=np.arange(1, len(AREA) + 1), area_m2=AREA, runoff_mm=r.vic("RUNOFF")[idx].sum(axis=0),
            net_exchange_mm=exchange[idx].sum(axis=0), mean_head_m=r.water_table[idx].mean(axis=0),
            mean_soil_storage_mm=soil[idx].mean(axis=0))))
    pd.DataFrame(annual_rows).to_csv(OUT / "feedback-annual.csv", index=False)
    pd.DataFrame(monthly_rows).to_csv(OUT / "feedback-monthly.csv", index=False)
    pd.concat(cell_rows).to_csv(OUT / "feedback-cells-2011.csv", index=False)

    t = on.t
    months = MONTH[YEAR >= 2009].unique()
    yearly = {}
    for label, var in {"evapotranspiration": "EVAP", "exchange": "GW_EXCHANGE"}.items():
        values = on.vic(var)
        monthly = np.array([values[np.flatnonzero(MONTH == p)].sum(axis=0) for p in months])
        yearly[label] = monthly[months.year < 2011].sum(axis=0) / 2
    pd.DataFrame(dict(cell_1based=np.arange(1, len(AREA) + 1), et_mm_year=yearly["evapotranspiration"],
                      net_exchange_mm_year=yearly["exchange"])).to_csv(OUT / "spatial_summary.csv", index=False)
    storage = np.zeros(WINDOWS)
    with nc.Dataset(on.history) as ds:
        for k in ["SOIL_MOIST", "WDEW", "SWE", "SNOW_CANOPY"]:
            state = np.asarray(ds["OUT_" + k][:WINDOWS]).reshape(WINDOWS, -1, len(AREA))
            storage += state.sum(axis=1) @ WEIGHTS
    t["surface_storage_change"] = pd.Series(storage, index=t.index).diff()
    t["gw_storage"] = t["STO-SY"] + t["STO-SS"]
    t["residual"] = t.PREC - t.EVAP - t.outlet - t.DEEP_EXIT - t.gw_storage - t.surface_storage_change
    assert t.residual.dropna().abs().max() < 1e-5
    budget = []
    for year in (2009, 2010):
        v = t.loc[YEAR == year].sum()
        budget.append(dict(year_UTC=year, OUT_PREC_mm=v.PREC, OUT_EVAP_mm=v.EVAP, OUT_RUNOFF_mm=v.RUNOFF,
                           OUT_GW_EXCHANGE_mm=v.GW_EXCHANGE, outlet_mm=v.outlet, deep_export_mm=v.DEEP_EXIT,
                           groundwater_storage_change_mm=v.gw_storage, surface_storage_change_mm=v.surface_storage_change,
                           coupled_residual_mm=v.residual))
    pd.DataFrame(budget).to_csv(OUT / "annual_model_budget.csv", index=False)


def write_storm(on):
    """May 2010 storm at the three-hour coupling interval, on EST window ends."""
    may = pd.read_csv(INPUTS / "observations/may-2010-storm.csv", index_col=0, parse_dates=True)
    may.columns = ["obs_flow", "obs_W1", "obs_W2"]
    t = on.t.assign(gw_storage=on.t["STO-SY"] + on.t["STO-SS"])
    model = t[["outlet", "W2", "W3", "PREC", "gw_storage"]].copy()
    model.index -= pd.Timedelta(hours=5)
    may[model.columns] = model.reindex(may.index)
    assert may.notna().all().all()
    may.to_csv(OUT / "may-storm.csv")


def write_soil_probes(on, off):
    """Summer soil moisture at 0.5 m in the probe cells, two registrations of the probe positions."""
    sensors = pd.read_csv(INPUTS / "observations/soil-probes-0.5m.csv", parse_dates=["date_EST"])
    cells = pd.read_csv(INPUTS / "site/soil-probes.csv")
    layer = {"VIC-MF6": on.layer3_daily(), "Return off": off.layer3_daily()}
    vic = RESULTS / "standalone-vic/soil-layer3-daily.csv"
    if vic.exists():
        layer["VIC"] = pd.read_csv(vic, index_col=0, parse_dates=True).rename(columns=int)
    rows = []
    for probe in cells.itertuples():
        for year in (2009, 2010):
            for month in (6, 7, 8):
                o = sensors[(sensors.nest == probe.nest) & (sensors.date_EST.dt.year == year)
                            & (sensors.date_EST.dt.month == month)].set_index("date_EST").vwc
                if o.empty:
                    continue
                for model, d in layer.items():
                    s = d.loc[o.index, probe.cell]
                    assert s.notna().all()
                    e = s - o
                    rows.append(dict(registration=probe.registration, nest=probe.nest, cell=probe.cell, year=year,
                                     month=month, model=model, days=len(o), obs_mean=o.mean(), sim_mean=s.mean(),
                                     daily_mae=e.abs().mean(), daily_bias=e.mean()))
    monthly = pd.DataFrame(rows)
    monthly.to_csv(OUT / "soil-probe-monthly.csv", index=False)
    m = monthly.assign(abs_month_error=(monthly.sim_mean - monthly.obs_mean).abs(),
                       w_mae=monthly.daily_mae * monthly.days, w_bias=monthly.daily_bias * monthly.days)
    pooled = m.groupby(["registration", "year", "model"]).apply(lambda g: pd.Series(dict(
        nests=g.nest.nunique(), nest_months=len(g), probe_days=int(g.days.sum()),
        daily_mae=g.w_mae.sum() / g.days.sum(), daily_bias=g.w_bias.sum() / g.days.sum(),
        monthly_mae=g.abs_month_error.mean())), include_groups=False).reset_index()
    pooled.to_csv(OUT / "soil-probe-mae.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    write_site()
    on, off = Run("return-on"), Run("return-off")
    write_series(on, off)
    write_budgets(on, off)
    write_storm(on)
    write_soil_probes(on, off)
    print("wrote", OUT)
