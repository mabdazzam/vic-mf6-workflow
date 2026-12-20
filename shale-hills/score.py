"""Score extracted Shale Hills runs against the daily observations.

For each case and year, writes NSE, log NSE, KGE, mean bias, the mean absolute
error on the lowest 20% of observed flows, the high-flow volume ratio (days at
or above the 90th percentile) and the depth RMSE at wells W1 and W2 to
results/scores.csv, and the annual water budget to results/budgets.csv.
The paper's tables are computed from the same daily.csv files by the figure
scripts in vic-mf6-paper.

Usage: python3 score.py CASE [CASE ...]   (run extract.py first)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
obs = pd.read_csv(HERE / "inputs/observations/daily.csv", index_col="date_EST", parse_dates=True)
# log NSE offset: one hundredth of the mean observed 2009-2010 flow, the same for every model
EPS = obs.loc["2009":"2010", "Flow"].mean() / 100


def nse(a, b):
    return 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()


def score(d, year, case):
    y = obs.loc[str(year)]
    q = y.Flow.dropna()
    f = d.Flow.reindex(q.index)
    assert f.notna().all(), f"{case} {year}: missing simulated flow"
    high, low = q >= q.quantile(0.9), q <= q.quantile(0.2)
    row = dict(model=case, year=year, flow_days=len(q), nse=nse(q, f),
               log_nse=nse(np.log(q + EPS), np.log(f + EPS)),
               kge=1 - np.linalg.norm([q.corr(f) - 1, f.std() / q.std() - 1, f.mean() / q.mean() - 1]),
               bias_mm_day=(f - q).mean(), low_mae_mm_day=(q[low] - f[low]).abs().mean(),
               high_flow_volume_ratio=f[high].sum() / q[high].sum())
    for source, label in [("W2", "W1"), ("W3", "W2")]:
        w = y[source].dropna()
        pred = d[source].reindex(w.index)
        assert pred.notna().all(), f"{case} {year}: missing simulated depth at {label}"
        row[label + "_rmse_m"] = np.sqrt(((pred - w) ** 2).mean())
    return row


def main(cases):
    rows, budgets = [], []
    for case in cases:
        run = HERE / "results" / case
        d = pd.read_csv(run / "daily.csv", index_col="date_EST", parse_dates=True)
        t = pd.read_csv(run / "three-hour.csv", index_col="end_UTC", parse_dates=True)
        for year in (2009, 2010, 2011):
            rows.append(score(d, year, case))
        for year, y in t.groupby((t.index - pd.Timedelta(seconds=1)).year):
            s = y[["PREC", "EVAP", "RUNOFF", "CHANNEL", "SEEPAGE", "DEEP_EXIT", "up", "down", "outlet"]].sum()
            budgets.append(dict(model=case, year=year, **s, channel_share=s.CHANNEL / s.outlet,
                                runoff_share=s.RUNOFF / s.outlet, seepage_share=s.SEEPAGE / s.outlet))
    scores, budget = pd.DataFrame(rows), pd.DataFrame(budgets)
    scores.to_csv(HERE / "results/scores.csv", index=False)
    budget.to_csv(HERE / "results/budgets.csv", index=False)
    print(scores.round(3).to_string(index=False))
    print(budget[["model", "year", "PREC", "EVAP", "outlet", "RUNOFF", "CHANNEL", "SEEPAGE", "up", "down"]]
          .round(1).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
