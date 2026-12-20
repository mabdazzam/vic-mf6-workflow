"""Replay the standalone differential-evolution searches from their records.

Usage: python3 -B replay_de.py

For standalone-vic and standalone-mf6, rebuild the SciPy search from
payload/config.json (bounds, seed, population, generations; x0 and the fixed
options as in payload/standalone_*.py) and answer each objective call from
records/evaluations.csv, so no model runs. Checks that the calls reproduce
the 240 recorded parameter sets in order and end at the selected set.
Parameters are matched to 1e-12 relative, because numpy builds can differ in
the last digit (the study's evaluation tags hash the exact JSON values).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

HERE = Path(__file__).resolve().parent
failed = False
for kind in ("vic", "mf6"):
    folder = HERE / f"standalone-{kind}"
    config = json.loads((folder / "payload/config.json").read_text())
    names = list(config["bounds"])
    log = [config.get("logarithmic", {}).get(n, True) for n in names]
    base = dict(config["baseline_parameters"])
    if kind == "vic":
        base.update(Ds=.1, Dsmax=10., Ws=.8)  # starting ARNO values in standalone_vic.py
    bounds = [tuple(np.log10(b)) if g else tuple(b) for b, g in zip(config["bounds"].values(), log)]
    x0 = [np.log10(base[n]) if g else base[n] for n, g in zip(names, log)]
    table = pd.read_csv(folder / "records/evaluations.csv", float_precision="round_trip")
    values = table[names].to_numpy()
    calls = []

    def objective(x):
        p = [10 ** v if g else v for v, g in zip(x, log)]
        hit = np.flatnonzero(np.all(np.isclose(values, p, rtol=1e-12, atol=0), axis=1))
        if len(hit) != 1:
            raise SystemExit(f"{kind}: call {len(calls) + 1} has no recorded evaluation")
        calls.append(hit[0])
        return float(table.objective[hit[0]])

    r = differential_evolution(objective, bounds, x0=x0, popsize=config["popsize"], maxiter=config["maxiter"],
                               seed=config["seed"], workers=map, updating="deferred", polish=False, tol=.01, atol=0)
    selected = json.loads((folder / "records/selection.json").read_text())["selection"]
    in_order = calls == list(range(len(table)))
    best = table.evaluation[calls[int(np.argmin([table.objective[i] for i in calls]))]]
    ok = in_order and len(calls) == 240 and best == selected["evaluation"] and np.isclose(r.fun, selected["objective"], rtol=1e-15)
    failed |= not ok
    print(f"{'ok  ' if ok else 'FAIL'}  standalone-{kind}: {len(calls)} calls, recorded order {in_order}, "
          f"best {best} J={r.fun:.6f} (selected {selected['evaluation']})")
sys.exit(1 if failed else 0)
