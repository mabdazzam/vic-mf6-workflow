"""Five blocks of fresh annual simulations on one exclusive node."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import numpy as np
import pandas as pd
from placement import cpu_groups

here=Path(__file__).resolve().parent
site=sys.argv[1]
regional=site=='regional'
layouts=[(1,1),(4,1),(8,1),(1,4),(1,8)]
if regional:
    layouts.append((1,16))
suite=here/'results'/os.environ['SLURM_JOB_ID']
suite.mkdir(parents=True)
schedule=[]
rng=random.Random(441)
# Interleave repeats and rotate a seeded layout order to vary position in each block.
order=layouts.copy()
rng.shuffle(order)
for b in range(1,6):
    schedule.extend((b,*layout) for layout in order)
    order=order[1:]+order[:1]
(suite/'design.json').write_text(json.dumps(dict(site=site,host=socket.gethostname(),order=schedule,
    topology=subprocess.check_output(['lscpu','-e'],text=True),affinity=sorted(os.sched_getaffinity(0))),indent=2))
for block,v,m in schedule:
    outer,land=cpu_groups(v,m)
    args=['regional.py',str(v),str(m),'365',str(block)] if regional else ['shale.py','shale',str(v),str(m),str(block)]
    subprocess.run([sys.executable,str(here/args[0]),*args[1:]],check=True)
    name=('rio2010' if regional else 'shale')+f'-v{v}-m{m}'
    sample=suite/name/f'b{block}'
    log=(sample/f'r{block}.log').read_text(errors='replace')
    observed={(g,int(r),int(c)) for g,r,c in re.findall(r'affinity BENCH_(OUTER|VIC)_CPUS rank=(\d+) cpus=\{(\d+)\}',log)}
    expected={(g,i,c) for g,cores in [('OUTER',outer),('VIC',land)] for i,c in enumerate(cores)}
    assert observed==expected,(observed,expected)
    if regional:
        compact=sample/f'compact-{block}'
        p=json.loads((compact/'provenance.json').read_text())
        invariants=[p[k] for k in ['source_parameter_sha256','forcing_sha256','mf6_library_sha256','management_cells_sha256']]
        invariants.append(json.loads((compact/'prepared.json').read_text())['checkpoint_sha256'])
        f=suite/'common-inputs.json'
        if f.exists():
            assert json.loads(f.read_text())==invariants
        else:
            f.write_text(json.dumps(invariants))
        if m>1 and block>1:
            np.testing.assert_array_equal(np.load(compact/'partition_mask.npy'),np.load(suite/name/'b1/compact-1/partition_mask.npy'))
    print('Finished and verified',block,v,m,flush=True)

samples=[]; states={}
for block,v,m in schedule:
    label=('rio2010' if regional else 'shale')+f'-v{v}-m{m}'
    path=suite/label/f'b{block}'
    data=pd.read_csv(path/'repeats.csv').iloc[0]
    if regional:
        c=path/f'compact-{block}'
        h=np.load(c/'restart.npz')['refined_heads']
        balance=pd.read_csv(c/'daily_water_balance.csv')
        assert len(balance)==365
        volume=balance.exchange_m3.sum()
    else:
        h=np.load(path/'heads.npy')
        volume=data.applied_m3
    states[block,v,m]=(h,volume)
    samples.append(dict(block=block,vic=v,mf6=m,wall_s=data.wall_s,active_physical_cores=1+v+m))
for r in samples:
    b=r['block']; v=r['vic']; m=r['mf6']
    h,q=states[b,v,m]; h0,q0=states[b,1,1]
    r.update(max_final_head_difference_m=float(np.abs(h-h0).max()),annual_exchange_difference_m3=float(q-q0))
d=pd.DataFrame(samples)
d.to_csv(suite/'paired-runs.csv',index=False)
s=d.groupby(['vic','mf6']).wall_s.agg(['min','median','max'])
s['speedup']=s.loc[(1,1),'median']/s['median']
s['active_core_efficiency']=[row.speedup*3/(1+v+m) for (v,m),row in s.iterrows()]
s.to_csv(suite/'summary.csv')
print(s)
