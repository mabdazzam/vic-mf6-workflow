"""Build the three controlled model decks and record the selected archive member."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

import netCDF4 as nc
import numpy as np
import pandas as pd
import yaml

here=Path(__file__).resolve().parent
site=here.parents[1]
old=here.parent/"shallow-regolith"
baseline=old/"validation-2011"
archive=Path(json.loads((site/"analysis/final-paper-v1/design.json").read_text())["baseline_archive"])
cfg=yaml.safe_load((baseline/"config.yml").read_text())
rank=pd.read_csv(old/"channel-assessment/archive-storm-volumes.csv").merge(
    pd.read_csv(old/"event-volumes.csv")[["peak","observed"]],on="peak")
rank["year"]=rank.peak.str[:4].astype(int)
rank["error"]=(rank.volume_mm-rank.observed).abs()
annual=rank.groupby(["evaluation","year"]).error.mean().unstack()
best=annual.div(annual.median()).mean(axis=1).idxmin()
par=json.loads((archive.parent/best/"parameters.json").read_text())
ref=json.loads((archive/"parameters.json").read_text())
source=here.parent/"cesm-field-replay/inputs/parameters.nc"
audit={}
midpoint = sys.argv[1:] == ["midpoint"]
for case in (["midpoint"] if midpoint else ["yield","soil","joint"]):
    run=here/case
    mf=run/"mf6"
    mf.mkdir(parents=True,exist_ok=True)
    if (run/"output").exists(): raise FileExistsError(run/"output")
    for f in (baseline/"mf6").iterdir():
        if f.suffix in {".nam",".api",".disv",".ic",".npf",".sto",".drn",".ims",".oc",".tdis"}:
            shutil.copyfile(f,mf/f.name)
    inv=np.loadtxt(baseline/"aquifer.txt")
    sy=par["sy"] if case in ["yield","joint"] else ref["sy"]
    if midpoint:
        sy=(ref["sy"]+par["sy"])/2
    soil=par["soil_k_scale"] if case in ["soil","joint"] else ref["soil_k_scale"]
    np.testing.assert_allclose(inv[:,3],ref["sy"])
    inv[:,3]=sy
    np.savetxt(run/"aquifer.txt",inv,fmt="%.17g")
    if sy!=ref["sy"]:
        f=mf/"FLOW.sto"
        before,block=f.read_text().split("  sy  LAYERED\n")
        lead,rest=block.split("    INTERNAL  FACTOR  1.0\n",1)[1].split("    INTERNAL  FACTOR  1.0\n",1)
        vals=np.fromstring(lead,sep=" ")
        assert len(vals)==len(inv)
        np.testing.assert_allclose(vals,ref["sy"])
        val=" ".join([format(sy,".17g")]*len(vals))
        f.write_text(before+"  sy  LAYERED\n    INTERNAL  FACTOR  1.0\n      "+val+"\n    INTERNAL  FACTOR  1.0\n"+rest)
    param=source
    if soil!=ref["soil_k_scale"]:
        param=run/"parameters.nc"
        shutil.copyfile(source,param)
        with nc.Dataset(param,"r+") as f:
            f["Ksat"][:]=f["Ksat"][:]*soil/ref["soil_k_scale"]
    global_text=(baseline/"global.txt").read_text()
    assert str(source) in global_text
    (run/"global.txt").write_text(global_text.replace(str(source),str(param)).replace(str(baseline),str(run)))
    config=yaml.safe_load((baseline/"config.yml").read_text().replace(str(baseline),str(run)))
    config["vic"]["mpi_processes"]=2
    (run/"config.yml").write_text(yaml.safe_dump(config))
    audit[case]={"sy":sy,"soil_k_scale":soil,"aquifer_sha256":hashlib.sha256((run/"aquifer.txt").read_bytes()).hexdigest()}
record="midpoint-inputs.json" if midpoint else "selection-inputs.json"
(here/record).write_text(json.dumps(dict(archive_member=best,cases=audit,baseline=ref),indent=2))
