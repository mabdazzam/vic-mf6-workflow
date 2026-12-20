"""Prepare matched 2008–2010 CESM runs using the released field replay deck."""
from pathlib import Path
import json
import re
import shutil
import sys

import numpy as np
import yaml

here = Path(__file__).resolve().parent
site = here.parents[1]
ref = here.parent / "cesm-field-replay"
selected = json.loads((site/"analysis/final-paper-v1/design.json").read_text())
g = np.load(Path(selected["baseline_archive"])/"inputs/geometry.npz")
top = g["interface"]
rock = g["gw_botm"][0]
thickness = top-rock
horizon = np.maximum(g["top"]-1.6, rock)
# At a pinchout, distribute the remaining thin part across a finite numerical cell.
split = np.clip(horizon, rock+.10*thickness, top-.10*thickness)
bottoms = np.stack([split, *g["gw_botm"]])
tops = np.stack([top, split, rock])
fraction = np.clip((tops[:2]-horizon)/(tops[:2]-bottoms[:2]),0,1)
np.testing.assert_allclose((fraction*(tops[:2]-bottoms[:2])).sum(axis=0),top-horizon)


def layered(s, name, arrays):
    lines = ["  "+name+"  LAYERED"]
    for a in arrays:
        lines += ["    INTERNAL  FACTOR  1.0", "      "+" ".join(format(v,".17g") for v in a)]
    s,n = re.subn(r"(?ims)^  "+name+r"  LAYERED\n.*?(?=^  [a-zA-Z]|^END )","\n".join(lines)+"\n",s)
    assert n==1,name
    return s

cases = sys.argv[1:] or ["split", "fast"]
for case in cases:
    if case not in {"weighted", "moderate", "split", "fast"}:
        raise ValueError(case)
    ratio = {"split":1., "fast":3., "weighted":3., "moderate":1.3}[case]
    work=here/case
    mf=work/"mf6"
    if (work/"output").exists(): raise FileExistsError(work/"output")
    mf.mkdir(parents=True,exist_ok=True)
    for f in (ref/"inputs/mf6").iterdir():
        if f.suffix in {".nam",".api",".disv",".ic",".npf",".sto",".drn",".ims",".oc",".tdis"}:
            shutil.copyfile(f,mf/f.name)
    def modify(name,func):
        f=mf/name
        f.write_text(func(f.read_text()))
    if case in {"weighted", "moderate"}:
        # Match the vertically integrated transmissivity of the fully saturated split layers.
        # MF6 still computes the actual saturated thickness from its original single regolith cell.
        k = g["gw_k"].copy()
        k[0] *= 1 + (ratio-1)*(top-horizon)/thickness
        expected = (g["gw_k"][0]*(1+(ratio-1)*fraction)*(tops[:2]-bottoms[:2])).sum(axis=0)
        np.testing.assert_allclose(k[0]*thickness, expected)
        modify("FLOW.npf",lambda s:layered(s,"k",k))
        shutil.copyfile(site.parent/"cesm-scaling-discovery/payload/shale/aquifer.txt", work/"aquifer.txt")
    else:
        np.savez(here/"layers.npz",tops=tops,bottoms=bottoms,fraction=fraction)
        modify("FLOW.disv",lambda s:layered(s.replace("NLAY  2","NLAY  3"),"botm",bottoms))
        def dup(a):return a[[0,0,1]].copy()
        k=dup(g["gw_k"])
        k[:2]*=1+(ratio-1)*fraction
        modify("FLOW.npf",lambda s:layered(layered(s,"k",k),"k33",dup(g["gw_k33"])))
        modify("FLOW.ic",lambda s:layered(s,"strt",dup(g["initial_layer_heads"])))
        modify("FLOW.sto",lambda s:layered(layered(s,"sy",dup(g["gw_sy"])),"ss",dup(g["gw_ss"])))
        modify("deep_exit.drn",lambda s:re.sub(r"(?m)^  2 (\d+ )",r"  3 \1",s))
        # Assign stream drains according to bed elevation. Preserve original stage and conductance.
        def drain(m):
            cell=int(m[1])-1
            return "  "+str(1 if float(m[2])>=split[cell] else 2)+" "+m[1]+" "+m[2]
        modify("channel.drn",lambda s:re.sub(r"(?m)^  1 (\d+) ([-+\d.Ee]+)",drain,s))
        np.savetxt(work/"aquifer.txt",np.column_stack([top,top,split,g["gw_sy"][0]]),fmt="%.17g")
    def tdis(s):
        a,b=s.split("BEGIN perioddata\n")
        return a.replace("11688","8768")+"BEGIN perioddata\n"+(b.splitlines()[0]+"\n")*8768+"END perioddata\n"
    modify("shale_hills.tdis",tdis)
    cfg=yaml.safe_load((ref/"config.yml").read_text())
    cfg["vic"]["global_file"]=str(work/"global.txt")
    cfg["mf6"]["namefile"]=str(mf/"mfsim.nam")
    cfg["run"]["directory"]=str(work/"output")
    (work/"config.yml").write_text(yaml.safe_dump(cfg))
    (work/"global.txt").write_text((ref/"inputs/global.txt").read_text().replace("NRECS 35064","NRECS 26304").replace("RESULT_DIR "+str(ref)+"\n","RESULT_DIR "+str(work)+"\n"))
    (work/"run.sh").write_text((ref/"run.sh").read_text().replace('project=$(cd ../../../.. && pwd)', 'project=$(cd ../../../../.. && pwd)').replace('$project/studies/cesm-scaling-discovery/payload/shale/aquifer.txt',str(work/"aquifer.txt")))
