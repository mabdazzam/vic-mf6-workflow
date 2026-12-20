"""Aggregate the Rio Grande scaling blocks (bounded exchange, Discovery 5218 nodes).

Usage: python3 -B aggregate.py  -> scaling-summary.csv, scaling-equivalence.csv, prints both.
Reads controlled/results/JOB/rio2010-vV-mM-physical/bB/{median.json, repeats.csv, compact-B/...}.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "controlled/results"
rows, final = [], {}
for med in sorted(RES.glob("*/rio2010-v*-m*-physical/b*/median.json")):
    lay = med.parents[1].name
    v, m = map(int, re.match(r"rio2010-v(\d+)-m(\d+)-physical", lay).groups())
    block = int(med.parent.name[1:])
    d = json.loads(med.read_text())
    comp = next(med.parent.glob("compact-*"))
    prof = json.loads((comp / "component_profile.json").read_text())
    if prof.get("status") != "completed" or prof.get("completed_days") != 365:
        continue
    rows.append(dict(job=med.parents[2].name, block=block, vic=v, mf6=m, **d))
    z = np.load(comp / "restart.npz")
    wb = pd.read_csv(comp / "daily_water_balance.csv")
    final[(v, m, block)] = (z, wb)
t = pd.DataFrame(rows)
if t.empty:
    raise SystemExit("no completed runs")
print("keys in restart.npz:", final[next(iter(final))][0].files)
g = t.groupby(["vic", "mf6"])
s = g.wall_s.agg(["count", "median", "min", "max"])
s["spread_pct"] = 100 * (s["max"] - s["min"]) / s["median"]
for c in ["mf6_seconds", "vic_spawn_seconds", "management_and_controller_seconds", "total_seconds"]:
    s[c] = g[c].median()
s["minutes"] = s["median"] / 60
s["processes"] = [v + m + 1 for v, m in s.index]
s["core_hours"] = s["median"] / 3600 * s.processes
for ref in [(1, 1), (1, 2)]:
    if ref in s.index:
        s[f"speedup_vs_v{ref[0]}m{ref[1]}"] = s.loc[ref, "median"] / s["median"]
        s[f"mf6_speedup_vs_v{ref[0]}m{ref[1]}"] = s.loc[ref, "mf6_seconds"] / s["mf6_seconds"]
s.round(3).to_csv(HERE / "scaling-summary.csv")
print(s.round(3).to_string())
# equivalence: final heads and annual net exchange against the serial baseline in the same block
eq = []
for (v, m, b), (z, wb) in final.items():
    base = final.get((1, 1, b))
    if base is None or (v, m) == (1, 1):
        continue
    row = dict(vic=v, mf6=m, block=b)
    for k in z.files:
        a, r = np.asarray(z[k], float), np.asarray(base[0][k], float)
        if a.shape == r.shape and a.size > 1:
            ok = np.isfinite(a) & np.isfinite(r)
            row[f"max_abs_{k}"] = float(np.abs(a[ok] - r[ok]).max()) if ok.any() else np.nan
    row["annual_exchange_diff_m3"] = float(wb.exchange_m3.sum() - base[1].exchange_m3.sum())
    row["annual_outlet_diff_m3"] = float(wb.outlet_m3.sum() - base[1].outlet_m3.sum())
    eq.append(row)
e = pd.DataFrame(eq)
e.to_csv(HERE / "scaling-equivalence.csv", index=False)
print(e.to_string() if len(e) else "no baseline yet for equivalence")
