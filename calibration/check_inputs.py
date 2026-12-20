"""Check that the selected coupled parameters are the values baked into the
workflow's default Shale Hills inputs.

Usage: python3 -B check_inputs.py [WORKFLOW/shale-hills]

Reads coupled/selected_parameters.json beside this script and, in the given
shale-hills folder, inputs/parameters.nc, the MODFLOW 6 deck in inputs/mf6
and the coupling settings that prepare.py writes (plus results/*/config.yml
if cases are staged). Multipliers are checked against the source soil and
geology classes of the published Shale Hills model (Complex.soil and
Complex.geol). Prints one line per check; exits 1 if any check fails.
"""
import ast
import json
import re
import sys
from pathlib import Path

import netCDF4
import numpy as np

HERE = Path(__file__).resolve().parent
SITE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "shale-hills"
INPUTS = SITE / "inputs"
SEL = json.loads((HERE / "coupled/selected_parameters.json").read_text())
P, FIXED, HORIZON = SEL["parameters"], SEL["fixed"], SEL["shallow_horizon"]

# Source classes (m/s): Complex.soil sha256 c28b61a0..., Complex.geol sha256 926775ea...
KSATV = np.array([1.625e-5, 1.862e-5, 1.086e-5, 6.762e-6, 3.705e-5])
KSATH = np.array([1.202e-5, 9.802e-6, 2.263e-5, 3.047e-5, 6.962e-5])
ROCK_KH, ROCK_KV = 1.202e-7, 1.625e-7
RMIN = np.array([125, 150, 150, 100, 125] + [150] * 7, float)  # s/m per vegetation class, model.py
DAY = 86400.
failures = []


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def same(a, b, rtol=1e-12):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return bool(np.allclose(a, b, rtol=rtol, atol=0)), float(np.max(np.abs(a / b - 1)))


def array(path, name):
    """Layered or single INTERNAL array from an MF6 text file, as (layers, cells)."""
    text = Path(path).read_text()
    block = re.search(rf"(?ms)^  {name}(?:  LAYERED)?\n(.*?)(?=^  [a-z]|^END )", text).group(1)
    parts = re.split(r"(?m)^\s*INTERNAL\s+FACTOR\s+(\S+)\n", block)[1:]
    return np.array([float(f) * np.array(v.split(), float) for f, v in zip(parts[::2], parts[1::2])])


def records(path):
    lines = Path(path).read_text().split("BEGIN period")[1].splitlines()[1:]
    return [l.split() for l in lines if l.strip() and not l.startswith("END")]


# VIC parameters
with netCDF4.Dataset(INPUTS / "parameters.nc") as f:
    v = {k: np.asarray(f[k][:], float) for k in ("infilt", "Ksat", "rmin", "depth", "elev", "Ds", "Dsmax", "Ws", "c")}
check("infilt", *same(v["infilt"], P["infilt"]))
ksat = v["Ksat"][:, 0, :] / (1000 * DAY * P["soil_k_scale"])  # back to source m/s
soil = np.abs(ksat[0][:, None] / KSATV - 1).argmin(axis=1)
check("soil_k_scale (VIC Ksat = class KSATV x scale, all layers)", *same(ksat, KSATV[soil][None, :]))
check("rmin_scale (VIC rmin = class rmin x scale)", *same(v["rmin"][:, 0, :], (RMIN * P["rmin_scale"])[:, None]))
check("fixed VIC soil depth 0.6 m", *same(v["depth"].sum(axis=0), FIXED["soil_depth_m"]))
for k, x in FIXED["vic_baseflow_defaults"].items():
    check(f"fixed VIC {k} = {x}", *same(v[k], x))

# MODFLOW 6 deck
mf = INPUTS / "mf6"
top, botm = array(mf / "FLOW.disv", "top")[0], array(mf / "FLOW.disv", "botm")
land = v["elev"][0]
check("upper layer top = land - 0.6 m", *same(top, land - FIXED["soil_depth_m"]))
check("lower layer thickness 2 m", *same(botm[0] - botm[1], FIXED["lower_layer_thickness_m"]))
k, k33 = array(mf / "FLOW.npf", "k"), array(mf / "FLOW.npf", "k33")
check("gw_kv_scale (upper K33 = class KSATV x scale)", *same(k33[0], KSATV[soil] * DAY * P["gw_kv_scale"]))
horizon = np.maximum(land - HORIZON["depth_below_land_m"], botm[0])
factor = 1 + (HORIZON["kh_multiplier"] - 1) * (top - horizon) / (top - botm[0])
check("gw_k_scale with 1.3x shallow horizon (upper K = class KSATH x scale x factor)",
      *same(k[0], KSATH[soil] * DAY * P["gw_k_scale"] * factor))
print(f"      shallow-horizon factor {factor.min():.4f}-{factor.max():.4f}; upper K {k[0].min():.3f}-{k[0].max():.3f} m/day")
check("lower-layer K and K33 from source geology", *same(np.r_[k[1], k33[1]], np.r_[np.full(k[1].size, ROCK_KH * DAY), np.full(k33[1].size, ROCK_KV * DAY)]))
sy, ss = array(mf / "FLOW.sto", "sy"), array(mf / "FLOW.sto", "ss")
check("sy (upper layer, storm-refinement midpoint)", *same(sy[0], P["sy"]))
check("bedrock_sy (lower layer)", *same(sy[1], P["bedrock_sy"]))
check("specific storage 1e-5 1/m", *same(ss, FIXED["specific_storage_per_m"]))

# Cell areas and edges from the DISV vertices.
text = (mf / "FLOW.disv").read_text()
xy = {int(r[0]): (float(r[1]), float(r[2])) for r in (l.split() for l in text.split("BEGIN vertices")[1].split("END vertices")[0].splitlines()) if r}
tri = {int(r[0]): [int(i) for i in r[4:4 + int(r[3])]] for r in (l.split() for l in text.split("BEGIN cell2d")[1].split("END cell2d")[0].splitlines()) if r}
def triangle_area(a, b, c):
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2


area = np.array([triangle_area(*(xy[i] for i in tri[cell])) for cell in sorted(tri)])

deep = records(mf / "deep_exit.drn")
cells = np.array([int(r[1]) - 1 for r in deep])
check("deep drain on every lower cell at its bottom", len(deep) == len(area) and all(r[0] == "2" for r in deep)
      and same([float(r[2]) for r in deep], botm[1][cells])[0])
check("deep_resistance_length_m (deep conductance = K33_rock x area / L_d)",
      *same([float(r[3]) for r in deep], ROCK_KV * DAY * area[cells] / P["deep_resistance_length_m"], 1e-9))

# Channel drains come in pairs, one for each triangle beside a reach edge.
chan = records(mf / "channel.drn")
implied = []
for a, b in zip(chan[::2], chan[1::2]):
    shared = set(tri[int(a[1])]) & set(tri[int(b[1])])
    assert len(shared) == 2 and a[3] == b[3], (a, b)
    length = np.hypot(*np.subtract(*[xy[i] for i in shared]))
    bed = 3.71e-5 * DAY * 1.5 * length / 2  # bed conductance per unit drain_scale and thickness
    implied.append(min((float(a[3]) * t / bed for t in (0.11, 1.0)), key=lambda s: abs(s / P["drain_scale"] - 1)))
check(f"drain_scale ({len(chan)} channel drains, bed-only conductance)", *same(implied, P["drain_scale"], 1e-9))


# Coupling settings written by prepare.py
def literal(node, names):
    if isinstance(node, ast.Dict):
        return {literal(k, names): literal(x, names) for k, x in zip(node.keys, node.values)}
    if isinstance(node, ast.Name):
        return names.get(node.id, node.id)
    try:
        return ast.literal_eval(node)
    except ValueError:
        return None


tree = ast.parse((SITE / "prepare.py").read_text())
cases = next(literal(n.value, {}) for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CASES")
config = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "config")
staged = {p.parent.name: p for p in sorted((SITE / "results").glob("*/config.yml"))} if (SITE / "results").exists() else {}
settings = {}
for case, values in cases.items():
    settings[f"prepare.py {case}"] = literal(config, {"fraction": values[0]})["coupling"]
if staged:
    import yaml
    for case, path in staged.items():
        settings[f"results/{case}/config.yml"] = yaml.safe_load(path.read_text())["coupling"]
for where, c in settings.items():
    supply = FIXED["upward_supply_fraction"] if "return-on" in where else 0.0
    check(f"{where}: exchange_conductivity_scale", *same(c["exchange_conductivity_scale"], P["exchange_scale"]))
    check(f"{where}: exchange_length_m, interval_days, dry thickness",
          same([c["exchange_length_m"], c["interval_days"], c["upward_supply"]["dry_thickness_m"]],
               [FIXED["exchange_length_m"], FIXED["coupling_interval_days"], FIXED["upward_supply_dry_thickness_m"]])[0])
    check(f"{where}: upward supply fraction {supply}", c["upward_supply"]["fraction"] == supply)

print(f"{len(failures)} failed" if failures else "all checks passed")
sys.exit(1 if failures else 0)
