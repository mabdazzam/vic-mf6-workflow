"""Mapping test with nonmatching, non-nested grids.

Uses the framework's own code, imported read-only from the vic-mf6 source tree
(VICMF6_SRC, by default a vic-mf6 checkout beside this repository):
  - vicmf6.preprocess.exchange_builder.build_exchange_table  (offline overlap areas, shapely + FloPy + pyproj)
  - vicmf6.exchange.ExchangeTable                            (runtime depth-to-volume map and head average)
The land (VIC) grid is a regular 5 x 5 grid of 1 km cells in longitude-latitude, projected with an
equirectangular CRS on a sphere so that each VIC cell is an exact 1 km square in projected metres.
The groundwater (MF6) grid is a one-layer DIS grid rotated by 17 degrees and offset by a fraction of a cell,
with cell size 1 km / ratio. A nested, aligned grid is run as a control at integer ratios.
An independent polygon clipper (Sutherland-Hodgman, numpy, own rotation) checks the framework's areas.
Writes mapping_errors.csv, mapping_overlaps_ratio3.csv, mapping_geometry_ratio3.csv, mapping_summary.json.
"""
from pathlib import Path
import json
import math
import os
import sys
import time

import numpy as np

SRC = Path(os.environ.get("VICMF6_SRC", Path(__file__).resolve().parents[3] / "vic-mf6" / "src"))
sys.path.insert(0, str(SRC))
from vicmf6.preprocess.exchange_builder import build_exchange_table  # noqa: E402
from vicmf6.exchange import ExchangeTable  # noqa: E402

import flopy  # noqa: E402
import netCDF4  # noqa: E402
from pyproj import CRS, Transformer  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
WORK = OUT / "work"
R_EARTH = 6371000.0
CRS_TEXT = "+proj=eqc +R=6371000 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +units=m +no_defs"
NV = 5                      # VIC cells per side
DXV = 1000.0                # VIC cell size, m
LON0, LAT0 = 0.20, 0.10     # degrees, lower-left corner of the VIC domain
ANGLE = 17.0                # degrees, MF6 grid rotation
OFFSET = (0.37, 0.61)       # fraction of an MF6 cell, applied to the MF6 origin
RATIOS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]
NESTED = [1, 2, 4, 8, 16, 32]
RNG = np.random.default_rng(20261217)


def vic_projected_edges():
    """Projected VIC edges: x = R*lon, y = R*lat (radians) for this sphere eqc CRS."""
    dlon = math.degrees(DXV / R_EARTH)
    lon_e = LON0 + dlon * np.arange(NV + 1)
    lat_e = LAT0 + dlon * np.arange(NV + 1)
    return lon_e, lat_e, R_EARTH * np.radians(lon_e), R_EARTH * np.radians(lat_e)


def write_vic(folder):
    lon_e, lat_e, xe, ye = vic_projected_edges()
    lon_c, lat_c = 0.5 * (lon_e[:-1] + lon_e[1:]), 0.5 * (lat_e[:-1] + lat_e[1:])
    area = np.outer(np.diff(ye), np.diff(xe))  # projected areas, m2 (1e6 up to round-off)
    path = folder / "domain.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("y", NV)
        ds.createDimension("x", NV)
        ds.createVariable("lat", "f8", ("y",))[:] = lat_c
        ds.createVariable("lon", "f8", ("x",))[:] = lon_c
        ds.createVariable("mask", "i4", ("y", "x"))[:] = 1
        ds.createVariable("area", "f8", ("y", "x"))[:] = area
        ds.createVariable("frac", "f8", ("y", "x"))[:] = 1.0
    (folder / "global.txt").write_text(f"DOMAIN {path}\nDOMAIN_TYPE LAT lat\nDOMAIN_TYPE LON lon\n"
                                       "DOMAIN_TYPE MASK mask\nDOMAIN_TYPE AREA area\nDOMAIN_TYPE FRAC frac\n")
    return xe, ye, area


def mf6_layout(ratio, rotated):
    """Origin, rotation and shape of an MF6 grid that covers the VIC domain."""
    _, _, xe, ye = vic_projected_edges()
    d = DXV / ratio
    if not rotated:
        return dict(d=d, xoff=xe[0], yoff=ye[0], angle=0.0, nrow=int(round(NV * ratio)), ncol=int(round(NV * ratio)))
    th = math.radians(ANGLE)
    corners = np.array([[xe[0], ye[0]], [xe[-1], ye[0]], [xe[-1], ye[-1]], [xe[0], ye[-1]]])
    # local = R(-th) (p - o); choose o so that local coords of the domain start at >= one cell plus an offset
    rot = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
    loc = corners @ rot.T  # local coords relative to the global origin
    lo = loc.min(axis=0) - np.array([1.0 + OFFSET[0], 1.0 + OFFSET[1]]) * d
    hi = loc.max(axis=0) + d
    ncol = int(math.ceil((hi[0] - lo[0]) / d))
    nrow = int(math.ceil((hi[1] - lo[1]) / d))
    origin = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ lo
    return dict(d=d, xoff=float(origin[0]), yoff=float(origin[1]), angle=ANGLE, nrow=nrow, ncol=ncol)


def write_mf6(folder, lay):
    sim = flopy.mf6.MFSimulation(sim_name="map", sim_ws=str(folder), verbosity_level=0)
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0, 1, 1.0)])
    flopy.mf6.ModflowIms(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="gw")
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=lay["nrow"], ncol=lay["ncol"], delr=lay["d"], delc=lay["d"],
                            top=0.0, botm=-10.0, xorigin=lay["xoff"], yorigin=lay["yoff"], angrot=lay["angle"])
    flopy.mf6.ModflowGwfic(gwf, strt=0.0)
    flopy.mf6.ModflowGwfnpf(gwf, k=1.0)
    sim.write_simulation(silent=True)
    return folder / "mfsim.nam"


def mf6_cell_polygon(lay, row, col):
    """Independent cell corners: own rotation, not FloPy."""
    d, th = lay["d"], math.radians(lay["angle"])
    y0 = (lay["nrow"] - 1 - row) * d
    local = np.array([[col * d, y0], [(col + 1) * d, y0], [(col + 1) * d, y0 + d], [col * d, y0 + d]])
    c, s = math.cos(th), math.sin(th)
    return np.column_stack([lay["xoff"] + c * local[:, 0] - s * local[:, 1],
                            lay["yoff"] + s * local[:, 0] + c * local[:, 1]])


def clip_rect(poly, x0, x1, y0, y1):
    """Sutherland-Hodgman clip of a convex polygon by an axis-aligned rectangle."""
    def clip(pts, inside, inter):
        out = []
        n = len(pts)
        for i in range(n):
            p, q = pts[i], pts[(i + 1) % n]
            pin, qin = inside(p), inside(q)
            if pin:
                out.append(p)
                if not qin:
                    out.append(inter(p, q))
            elif qin:
                out.append(inter(p, q))
        return out
    pts = [tuple(p) for p in poly]
    for axis, val, keep_greater in [(0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)]:
        if not pts:
            break
        inside = (lambda p, a=axis, v=val, g=keep_greater: p[a] >= v if g else p[a] <= v)
        def inter(p, q, a=axis, v=val):
            t = (v - p[a]) / (q[a] - p[a])
            return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        pts = clip(pts, inside, inter)
    return np.array(pts) if len(pts) >= 3 else None


def poly_moments(P):
    """Exact integrals of 1, x, y, x^2, xy, y^2 over a simple polygon (Green's theorem)."""
    x, y = P[:, 0], P[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    A = cr.sum() / 2
    Sx = ((x + xn) * cr).sum() / 6
    Sy = ((y + yn) * cr).sum() / 6
    Sxx = ((x * x + x * xn + xn * xn) * cr).sum() / 12
    Syy = ((y * y + y * yn + yn * yn) * cr).sum() / 12
    Sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cr).sum() / 24
    return np.array([A, Sx, Sy, Sxx, Sxy, Syy])


_, _, XE, YE = vic_projected_edges()
XC, YC = 0.5 * (XE[0] + XE[-1]), 0.5 * (YE[0] + YE[-1])
# Head fields (m). Linear gradient 4.7 m/km; quadratic adds up to about 9 m of curvature across the 5 km domain.
FIELDS = {
    "linear": np.array([300.0, 0.004, -0.0025, 0.0, 0.0, 0.0]),
    "quadratic": np.array([300.0, 0.004, -0.0025, 2.0e-6, -1.0e-6, 1.4e-6]),
}


def field_mean(coef, M):
    """Mean of c0 + c1 X + c2 Y + c3 X^2 + c4 XY + c5 Y^2 with X = x - XC, Y = y - YC, from raw moments M."""
    A, Sx, Sy, Sxx, Sxy, Syy = M
    SX, SY = Sx - XC * A, Sy - YC * A
    SXX = Sxx - 2 * XC * Sx + XC * XC * A
    SYY = Syy - 2 * YC * Sy + YC * YC * A
    SXY = Sxy - XC * Sy - YC * Sx + XC * YC * A
    return (coef[0] * A + coef[1] * SX + coef[2] * SY + coef[3] * SXX + coef[4] * SXY + coef[5] * SYY) / A


def field_point(coef, x, y):
    X, Y = x - XC, y - YC
    return coef[0] + coef[1] * X + coef[2] * Y + coef[3] * X * X + coef[4] * X * Y + coef[5] * Y * Y


def run_case(ratio, rotated):
    tag = f"{'rot' if rotated else 'nested'}-{ratio:g}"
    folder = WORK / tag
    folder.mkdir(parents=True, exist_ok=True)
    xe, ye, vic_area = write_vic(folder)
    lay = mf6_layout(ratio, rotated)
    nam = write_mf6(folder, lay)
    table_path = folder / "exchange.csv"
    t0 = time.perf_counter()
    build_exchange_table(vic_global=folder / "global.txt", mf6_sim=nam, output=table_path, mf6_crs=CRS_TEXT,
                         interface_elevation_m=0.0, force=True)
    build_s = time.perf_counter() - t0
    table = ExchangeTable.from_csv(table_path)  # runtime validator: coverage within 1e-10 relative
    import csv
    rows = list(csv.DictReader(open(table_path)))
    vic_pos = np.array([int(r["vic_id"]) for r in rows])
    vrow = np.array([int(r["vic_row"]) for r in rows])
    vcol = np.array([int(r["vic_col"]) for r in rows])
    node = np.array([int(r["mf6_node"]) for r in rows])
    A_ij = np.array([float(r["overlap_area_m2"]) for r in rows])
    A_i = table.vic_area_vector_m2()
    nv = A_i.size

    # (a) area sums
    sumA = np.bincount(vic_pos, weights=A_ij, minlength=nv)
    rel_sum_err_table = np.abs(sumA - A_i) / A_i
    # independent geometry: own rotation + own clipper
    ncell = lay["nrow"] * lay["ncol"]
    indep = np.zeros_like(A_ij)
    raw_cover = np.zeros(nv)
    mf6_mom = {}
    for k in range(len(rows)):
        r_, c_ = divmod(node[k] - 1, lay["ncol"])
        P = mf6_cell_polygon(lay, r_, c_)
        Q = clip_rect(P, xe[vcol[k]], xe[vcol[k] + 1], ye[vrow[k]], ye[vrow[k] + 1])
        indep[k] = 0.0 if Q is None else poly_moments(Q)[0]
        if node[k] not in mf6_mom:
            mf6_mom[node[k]] = (poly_moments(P), P.mean(axis=0))
    raw_cover = np.bincount(vic_pos, weights=indep, minlength=nv) / A_i
    rel_row_diff = np.abs(A_ij - indep) / A_i[vic_pos]
    # MF6 cells lying wholly inside the VIC domain: sum over VIC cells must equal the MF6 cell area
    inner = []
    for n, (M, cen) in mf6_mom.items():
        r_, c_ = divmod(n - 1, lay["ncol"])
        P = mf6_cell_polygon(lay, r_, c_)
        if P[:, 0].min() > xe[0] and P[:, 0].max() < xe[-1] and P[:, 1].min() > ye[0] and P[:, 1].max() < ye[-1]:
            inner.append(abs(A_ij[node == n].sum() - M[0]) / M[0])

    # (b) volume conservation with random signed depths (mm), 200 realizations
    worst_rel, worst_abs = 0.0, 0.0
    passed = True
    for _ in range(200):
        depth = RNG.normal(0.0, 10.0, nv) * RNG.choice([1.0, 1e-3, 1e3], nv)
        res = table.map_vic_depth_to_model("GW", depth, node_count=ncell)
        expected = float(np.sum(depth * 1e-3 * A_i))
        got = float(res.volume_by_node_m3.sum())
        scale = float(np.sum(np.abs(depth * 1e-3 * A_i)))
        worst_abs = max(worst_abs, abs(got - expected))
        worst_rel = max(worst_rel, abs(got - expected) / scale)
        try:
            table.assert_full_mapping_conservation(depth, res.signed_volume, absolute_tolerance_m3=1e-6,
                                                   relative_tolerance=1e-12)
        except Exception:
            passed = False

    # (c) head averaging
    out = dict(case="rotated" if rotated else "nested", ratio=ratio, mf6_cell_m=lay["d"], mf6_cells=ncell,
               overlap_rows=len(rows), mean_overlaps_per_vic_cell=len(rows) / nv, build_seconds=build_s,
               max_rel_area_sum_error_table=float(rel_sum_err_table.max()),
               max_abs_raw_coverage_error_independent=float(np.abs(raw_cover - 1).max()),
               max_rel_row_area_diff_vs_independent=float(rel_row_diff.max()),
               n_inner_mf6_cells=len(inner),
               max_rel_inner_mf6_area_error=float(max(inner)) if inner else float("nan"),
               max_rel_volume_error=worst_rel, max_abs_volume_error_m3=worst_abs,
               framework_conservation_check_passed=passed)
    nodes_sorted = np.array(sorted(mf6_mom))
    for name, coef in FIELDS.items():
        exact_vic = np.empty(nv)
        for i in range(nv):
            # VIC positions follow row-major order of active cells (rows/cols from the table)
            r_, c_ = int(table.vic_rows()[i]), int(table.vic_cols()[i])
            Pv = np.array([[xe[c_], ye[r_]], [xe[c_ + 1], ye[r_]], [xe[c_ + 1], ye[r_ + 1]], [xe[c_], ye[r_ + 1]]])
            exact_vic[i] = field_mean(coef, poly_moments(Pv))
        for head_kind in ["centroid", "cellmean"]:
            heads = np.zeros(ncell)
            for n in nodes_sorted:
                M, cen = mf6_mom[n]
                heads[n - 1] = field_point(coef, *cen) if head_kind == "centroid" else field_mean(coef, M)
            contrib = table.head_contribution_for_model("GW", heads)
            mapped = table.finish_head_mapping(contrib.head_area_sum_m3, contrib.area_sum_m2)
            err = mapped - exact_vic
            out[f"{name}_{head_kind}_max_abs_error_m"] = float(np.abs(err).max())
            out[f"{name}_{head_kind}_rms_error_m"] = float(np.sqrt(np.mean(err ** 2)))
    if rotated and ratio == 3:
        import pandas as pd
        pd.DataFrame(dict(vic_position=vic_pos, vic_row=vrow, vic_col=vcol, mf6_node=node,
                          overlap_area_m2_framework=A_ij, overlap_area_m2_independent=indep)).to_csv(
            OUT / "mapping_overlaps_ratio3.csv", index=False, float_format="%.17g")
        geo = []
        for n in nodes_sorted:
            r_, c_ = divmod(n - 1, lay["ncol"])
            P = mf6_cell_polygon(lay, r_, c_)
            for v, (x, y) in enumerate(P):
                geo.append(dict(grid="mf6", cell=int(n), vertex=v, x_m=x - XE[0], y_m=y - YE[0]))
        for i in range(nv):
            r_, c_ = int(table.vic_rows()[i]), int(table.vic_cols()[i])
            for v, (x, y) in enumerate([(xe[c_], ye[r_]), (xe[c_ + 1], ye[r_]), (xe[c_ + 1], ye[r_ + 1]), (xe[c_], ye[r_ + 1])]):
                geo.append(dict(grid="vic", cell=i, vertex=v, x_m=x - XE[0], y_m=y - YE[0]))
        pd.DataFrame(geo).to_csv(OUT / "mapping_geometry_ratio3.csv", index=False, float_format="%.10g")
    return out


if __name__ == "__main__":
    import pandas as pd
    # Check the projection: lon/lat rectangle edges map to straight, axis-aligned lines in metres.
    tr = Transformer.from_crs("EPSG:4326", CRS.from_user_input(CRS_TEXT), always_xy=True)
    lon_e, lat_e, xe, ye = vic_projected_edges()
    gx, gy = tr.transform(np.repeat(lon_e, len(lat_e)), np.tile(lat_e, len(lon_e)))
    proj_dev = max(np.abs(np.asarray(gx) - np.repeat(xe, len(ye))).max(), np.abs(np.asarray(gy) - np.tile(ye, len(xe))).max())
    results = []
    for ratio in RATIOS:
        results.append(run_case(ratio, True))
        print(json.dumps(results[-1]), flush=True)
    for ratio in NESTED:
        results.append(run_case(ratio, False))
        print(json.dumps(results[-1]), flush=True)
    df = pd.DataFrame(results)
    df.to_csv(OUT / "mapping_errors.csv", index=False, float_format="%.6g")
    summary = dict(projection_max_deviation_m=float(proj_dev), crs=CRS_TEXT, vic_cells=NV * NV, vic_cell_m=DXV,
                   rotation_deg=ANGLE, origin_offset_fraction=OFFSET, framework_src=str(SRC))
    (OUT / "mapping_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
