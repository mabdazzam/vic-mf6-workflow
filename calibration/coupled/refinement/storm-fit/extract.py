"""Reduce the live study's native annual history to catchment fluxes and two well states."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import sys
import numpy as np
import pandas as pd
import netCDF4 as nc
from flopy.utils import CellBudgetFile

here=Path(__file__).resolve().parent
site=here.parents[1]
sys.path.insert(0,str(site))
from analyze import complete_daily_state, daily_windows

old=here.parent/"shallow-regolith"
paper=site/"analysis/final-paper-v1"
archive=Path(json.loads((paper/"design.json").read_text())["baseline_archive"])
g=np.load(archive/"inputs/geometry.npz")
area=g["area"]

def extract(case, *, path=None, out=None, periods=11688):
    ends=pd.date_range("2008-01-01 03:00",periods=periods,freq="3h")
    expected=np.arange(1,periods+1)/8
    if path is None:
        path=old/"validation-2011" if case=="reference" else here/case
    summary=json.loads((path/"output/diagnostics/run_summary.json").read_text())
    assert summary["windows"]==periods
    if out is None:
        out=here/"results"/case
    out.mkdir(parents=True,exist_ok=True)
    native=path/"mf6"
    cbc=native/"flow.cbc"
    stride,remainder=divmod(cbc.stat().st_size,periods)
    assert remainder==0
    mem=np.memmap(cbc,dtype="u1",mode="r")
    t=pd.DataFrame(index=ends)
    # Deck records have a fixed size. Read the layout from FloPy and check
    # every period and package before using the native arrays.
    with NamedTemporaryFile() as f:
        f.write(mem[:stride]);f.flush()
        with CellBudgetFile(f.name,precision="double") as probe:
            for i,h in enumerate(probe.recordarray):
                key=(h["paknam2"].strip() or h["text"].strip()).decode()
                if key=="FLOW-JA-FACE":continue
                pos=probe.iposheader[i]
                def header(off,dtype):
                    return np.ndarray((periods,),dtype,buffer=mem,offset=pos+off,strides=(stride,))
                np.testing.assert_array_equal(header(56,"<f8"),expected)
                assert (header(8,"S16")==h["text"]).all()
                record=probe.get_record(i).ravel()
                end=probe.iposheader[i+1] if i+1<len(probe.recordarray) else stride
                data=np.ndarray((periods,record.size),record.dtype,buffer=mem,
                                offset=end-record.nbytes,strides=(stride,record.itemsize))
                if record.dtype.names:
                    assert (header(112,"S16")==h["paknam2"]).all()
                    data=data["q"]
                factor=1000/area.sum()/8
                if key=="EXCHANGE":
                    t["down"]=np.maximum(data,0).sum(axis=1)*factor
                    t["up"]=-np.minimum(data,0).sum(axis=1)*factor
                else:
                    t[key]=-data.sum(axis=1)*factor
    with nc.Dataset(next((path/"output/vic/outputs").glob("hydro*.nc"))) as ds:
        origin=nc.date2num(pd.Timestamp("2008-01-01").to_pydatetime(),ds["time"].units,ds["time"].calendar)
        np.testing.assert_allclose(ds["time_bnds"][:,1]-origin,expected,rtol=0,atol=1e-8)
        for name in ["RUNOFF","GW_EXCHANGE","PREC","EVAP"]:
            t[name]=np.asarray(ds["OUT_"+name][:,0,:]) @ (area/area.sum())
    np.testing.assert_allclose(t.GW_EXCHANGE,t.down-t.up,atol=1e-7)
    residual=t.GW_EXCHANGE-t[["STO-SY","STO-SS","DEEP_EXIT","CHANNEL","SEEPAGE"]].sum(axis=1)
    assert residual.abs().max()<1e-6
    t["outlet"]=t.RUNOFF+t.CHANNEL+t.SEEPAGE
    dtype=np.dtype([("step","<i4"),("per","<i4"),("pt","<f8"),("time","<f8"),
              ("s","S16"),("nx","<i4"),("ny","<i4"),("l","<i4"),("h","<f8",(len(area),))])
    heads=np.memmap(native/"flow.hds",mode="r",dtype=dtype).reshape(periods,2)
    np.testing.assert_array_equal(heads["time"][:,0],expected)
    for label,row in pd.read_csv(archive/"well_mapping.csv").set_index("well").loc[["W2","W3"]].iterrows():
        c=row.cell-1
        h=heads["h"][:,:,c]
        wet=np.minimum(h,g["gw_layer_tops"][:,c])-g["gw_botm"][:,c]>1e-4
        t[label]=np.where(wet.any(axis=1),row.depth_reference_m-h[np.arange(periods),wet.argmax(axis=1)],np.nan)
    hourly,daily,full=daily_windows(pd.DataFrame({"outlet_m3":t.outlet*area.sum()/1000}),3)
    d=pd.DataFrame({"Flow":daily.outlet_m3*1000/area.sum()})
    for w in ["W2","W3"]:
        d[w]=complete_daily_state(t[w].to_numpy(),3,hourly.index)
    d=d.loc[full]
    if case=="reference":
        ref=pd.read_csv(old/"moderate-daily.csv",parse_dates=["date_EST"]).query("routing=='instant'").set_index("date_EST")
        np.testing.assert_allclose(d.loc[ref.index,ref.columns[:3]],ref.iloc[:,:3],atol=1e-7)
    d.to_csv(out/"daily.csv",index_label="date_EST")
    t.to_csv(out/"three-hour.csv",index_label="end_UTC")
    windows=pd.read_csv(path/"output/diagnostics/coupling_windows.csv")
    (out/"balance.json").write_text(json.dumps(dict(windows=periods,max_gw_residual_mm=residual.abs().max(),
        max_api_error_m3=windows.net_api_error_m3.abs().max(),max_vic_error_mm=windows.maximum_vic_water_error_mm.max()),indent=2))

if __name__=="__main__":
    for case in sys.argv[1:]:extract(case)
