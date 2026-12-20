"""Write the Rio Grande scaling inputs for the paper figure (bounded exchange, Discovery 5218 nodes).

Usage: python3 -B export_figure_inputs.py OUTDIR
Reads controlled/results/JOB/rio2010-vV-mM-physical/bB/ (completed 365-day runs only) and writes
paired-runs.csv, component-times.csv, summary.csv and design.json, the records the paper reads.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "controlled/results"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
comp_rows, runs, hosts = [], {}, {}
for med in sorted(RES.glob("*/rio2010-v*-m*-physical/b*/median.json")):
    v, m = map(int, re.match(r"rio2010-v(\d+)-m(\d+)-physical", med.parents[1].name).groups())
    block = int(med.parent.name[1:])
    comp = next(med.parent.glob("compact-*"))
    prof = json.loads((comp / "component_profile.json").read_text())
    if prof.get("status") != "completed" or prof.get("completed_days") != 365:
        continue
    alloc = json.loads((med.parent / "allocation.json").read_text())
    used = alloc["outer_cpus"] + alloc["vic_cpus"]
    assert len(set(used)) == len(used) == 1 + v + m, (v, m, block)
    assert all(c < 32 for c in used), "a process was placed on a hyperthread sibling"
    hosts[block] = alloc["host"]
    rep = pd.read_csv(med.parent / "repeats.csv")
    assert len(rep) == 1 and int(rep.repeat[0]) == block
    row = rep.iloc[0].to_dict(); row["repeat"] = block; row["vic"] = v; row["mf6"] = m
    comp_rows.append(row)
    runs[(v, m, block)] = (float(rep.wall_s[0]), np.load(comp / "restart.npz"), pd.read_csv(comp / "daily_water_balance.csv"))
paired = []
for (v, m, b), (wall, z, wb) in sorted(runs.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
    _, z0, wb0 = runs[(1, 1, b)]
    head = max(float(np.nanmax(np.abs(np.asarray(z[k], float) - np.asarray(z0[k], float)))) for k in ["heads", "refined_heads"])
    paired.append(dict(block=b, vic=v, mf6=m, wall_s=wall, active_physical_cores=1 + v + m,
                       max_final_head_difference_m=head,
                       annual_exchange_difference_m3=float(wb.exchange_m3.sum() - wb0.exchange_m3.sum()),
                       annual_outlet_difference_m3=float(wb.outlet_m3.sum() - wb0.outlet_m3.sum())))
p = pd.DataFrame(paired)
p.to_csv(out / "paired-runs.csv", index=False)
c = pd.DataFrame(comp_rows)
c = c[["repeat"] + [k for k in c.columns if k not in ("repeat", "vic", "mf6")] + ["vic", "mf6"]]
c.sort_values(["vic", "mf6", "repeat"]).to_csv(out / "component-times.csv", index=False)
s = p.groupby(["vic", "mf6"]).wall_s.agg(["min", "median", "max"])
s["speedup"] = s.loc[(1, 1), "median"] / s["median"]
s["active_core_efficiency"] = s.speedup * 3 / np.array([1 + v + m for v, m in s.index])
s.to_csv(out / "summary.csv")
wb0 = runs[(1, 1, 1)][2]
design = dict(site="regional", cpu="Intel Xeon Gold 5218, 2 sockets x 16 cores, 2.3 GHz, 192 GB",
              hosts={str(k): hosts[k] for k in sorted(hosts)}, repetitions=3,
              placement="one MPI process per physical core (logical CPUs 1-15 and 17-31); hyperthread siblings unused",
              excluded="v1-m28: failed at start; the regional land adapter requires river cells in every MODFLOW submodel",
              annual_exchange_m3=float(wb0.exchange_m3.sum()), annual_outlet_m3=float(wb0.outlet_m3.sum()),
              source="vicmf6-scaling-r3 jobs 716280-716282, exchange_bounds=physical")
(out / "design.json").write_text(json.dumps(design, indent=2) + "\n")
print(s.round(4).to_string())
print(p.groupby(["vic", "mf6"])[["max_final_head_difference_m", "annual_exchange_difference_m3", "annual_outlet_difference_m3"]].agg(lambda x: x.abs().max()).to_string())
