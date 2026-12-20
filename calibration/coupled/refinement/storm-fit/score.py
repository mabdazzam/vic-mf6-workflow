"""Select on calibration years, then evaluate only frozen selections in 2011."""
from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np

here=Path(__file__).resolve().parent
old=here.parent/"shallow-regolith"
site=here.parents[1]
paper=site/"analysis/final-paper-v1"
eps=json.loads((paper/"flow_regime_methods.json").read_text())["epsilon_mm_day"]
raw=pd.read_csv(paper/"paired_observations.csv",parse_dates=["date_EST"])
obs=raw[raw.model=="Observed"].pivot(index="date_EST",columns="variable",values="value")
cal_peaks=pd.DatetimeIndex(pd.read_csv(old/"event-volumes.csv",parse_dates=["peak"]).peak)
val_peaks=pd.DatetimeIndex(pd.read_csv(old/"storm-recessions.csv",parse_dates=["peak"]).peak.unique())
val_peaks=val_peaks[val_peaks.year==2011]
peaks=cal_peaks.append(val_peaks).sort_values()
cases=["reference","yield","soil","joint"]

def score(d,year,case):
    y=obs.loc[str(year)]
    q=y.Flow.dropna()
    f=d.Flow.reindex(q.index)
    assert f.notna().all()
    def nse(a,b):
        return 1-((a-b)**2).sum()/((a-a.mean())**2).sum()
    high=q>=q.quantile(.9)
    events=[]
    for peak in peaks[peaks.year==year]:
        days=pd.date_range(peak-pd.Timedelta(days=3),periods=7)
        paired=q.reindex(days)
        sim=d.Flow.reindex(days)
        assert len(paired.dropna())==len(sim.dropna())==7
        events.append(dict(model=case,year=year,peak=peak,obs_mm=paired.sum(),sim_mm=sim.sum(),
                      obs_peak_mm_day=paired.max(),sim_peak_mm_day=sim.max(),
                      daily_peak_lag=(sim.idxmax()-paired.idxmax()).days))
    frame=pd.DataFrame(events)
    row=dict(model=case,year=year,flow_days=len(q),nse=nse(q,f),log_nse=nse(np.log(q+eps),np.log(f+eps)),
        high_flow_volume_ratio=f[high].sum()/q[high].sum(),storm_mae_mm=(frame.obs_mm-frame.sim_mm).abs().mean(),
        observed_zero_days=(q==0).sum(),mean_sim_on_zero_days=f[q==0].mean())
    for raw_name,label in [("W2","W1"),("W3","W2")]:
        if raw_name in d:
            w=y[raw_name].dropna()
            pred=d[raw_name].reindex(w.index)
            assert pred.notna().all()
            row[label+"_rmse_m"]=np.sqrt(((pred-w)**2).mean())
    return row,events

def selection(cal):
    ref=cal.loc[cal.model=="reference"].set_index("year")
    ranks=[]
    for case,r in cal.groupby("model",sort=False):
        r=r.set_index("year")
        qualifies=((r.nse>ref.nse)&(r.storm_mae_mm<ref.storm_mae_mm)&
                   (r.log_nse>=ref.log_nse-.02)&(r.W1_rmse_m<=ref.W1_rmse_m+.02)&
                   (r.W2_rmse_m<=ref.W2_rmse_m+.02)).all()
        ranks.append(dict(model=case,eligible_balanced=bool(qualifies),
                          storm_ratio=(r.storm_mae_mm/ref.storm_mae_mm).mean()))
    ranks=pd.DataFrame(ranks).set_index("model").sort_values("storm_ratio")
    eligible=ranks[ranks.eligible_balanced]
    return dict(balanced=eligible.index[0] if len(eligible) else "reference",storm=ranks.index[0]),ranks

def main():
    out=here/"results"
    tested=cases+(["midpoint"] if "--midpoint" in sys.argv else [])
    frames={c:pd.read_csv(out/c/"daily.csv",index_col="date_EST",parse_dates=True) for c in tested}
    rows=[]; storms=[]
    for case,d in frames.items():
        for year in (2009,2010):
            r,e=score(d,year,case);rows.append(r);storms.extend(e)
    cal=pd.DataFrame(rows)
    choice,ranks=selection(cal)
    if len(tested)==len(cases):
        ranks.to_csv(out/"initial-ranking.csv")
        (out/"initial-selection.json").write_text(json.dumps(choice,indent=2))
    ranks.to_csv(out/"fit-ranking.csv")
    (out/"selected.json").write_text(json.dumps(choice,indent=2))
    for c in dict.fromkeys(["reference",choice["balanced"],choice["storm"]]):
        r,e=score(frames[c],2011,c);rows.append(r);storms.extend(e)
    s=pd.DataFrame(rows)
    s.to_csv(out/"scores.csv",index=False)
    pd.DataFrame(storms).to_csv(out/"storms.csv",index=False)
    # Check whether a single month accounts for the gains on the evaluation record.
    paired=obs.loc["2011","Flow"].dropna()
    sensitivity=[]
    for case in dict.fromkeys([choice["balanced"],choice["storm"]]):
        if case=="reference":
            continue
        for month in sorted(paired.index.month.unique()):
            q=paired[paired.index.month!=month]
            base=frames["reference"].loc[q.index,"Flow"]
            new=frames[case].loc[q.index,"Flow"]
            def gain(o,b,n):
                return (((o-b)**2).sum()-((o-n)**2).sum())/((o-o.mean())**2).sum()
            sensitivity.append(dict(case=case,omitted_month=month,paired_days=len(q),
                nse_gain=gain(q,base,new),log_nse_gain=gain(np.log(q+eps),np.log(base+eps),np.log(new+eps))))
    pd.DataFrame(sensitivity).to_csv(out/"2011-month-omission.csv",index=False)
    print(choice)
    print(s.round(4).to_string(index=False))
if __name__=="__main__":main()
