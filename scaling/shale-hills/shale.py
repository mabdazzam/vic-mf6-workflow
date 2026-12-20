"""Measure the unchanged production CLI. Each repeat starts from the frozen inputs."""
import csv
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import time

import yaml

from placement import cpu_groups
root = Path(__file__).resolve().parents[1]
site, nv, ng = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
source = root/site
settings = json.loads((source/'settings.json').read_text())
label = f'{site}-v{nv}-m{ng}'
block=int(sys.argv[4])
run_id=os.environ['SLURM_JOB_ID']
result=root/'controlled'/'results'/run_id/label/f'b{block}'
result.mkdir(parents=True)
env = os.environ.copy()
env['PYTHONPATH'] = str(root/'src')
for name in list(env):
    if name.startswith(('SLURM_', 'PMI_', 'PMIX_', 'OMPI_', 'VIC_GW_')):
        del env[name]
affinity = sorted(os.sched_getaffinity(0))
outer_cpus, vic_cpus = cpu_groups(nv,ng)
provenance = dict(outer_cpus=outer_cpus, vic_cpus=vic_cpus,
                  physical_cores=len(set(outer_cpus+vic_cpus)), shared=bool(set(outer_cpus)&set(vic_cpus)),
                  host=socket.gethostname(), cpus=affinity,
                  processor=subprocess.check_output(['lscpu'],text=True),
                  job=run_id, vic=nv, mf6=ng)
(result/'allocation.json').write_text(json.dumps(provenance,indent=2)+'\n')
if len(affinity) < 1 + nv + ng:
    raise RuntimeError(f'Slurm gave {len(affinity)} CPUs for {1+nv+ng} processes')
mf = result/'mf6'
shutil.copytree(source/f'm{ng}', mf, copy_function=os.link)
global_file = result/'global.txt'
global_file.write_text((source/'global.in').read_text().replace('@SITE@',str(source)).replace('@WORK@',str(result)))
samples = []
for i in [block]:
    run = result/f'r{i}'
    config = dict(run=dict(directory=str(run)),vic=dict(backend='cesm',global_file=str(global_file),
                  mpi_processes=nv, omp_threads=1,library=str(root/'libvic_shale.so')),
                  mf6=dict(namefile=str(mf/'mfsim.nam'),library=os.environ.get('BENCH_MF6_LIBRARY','/opt/shale/lib/libmf6.so'),max_solve_iterations=2000),
                  coupling=dict(exchange_table=str(mf/'exchange.csv'),interval_days=settings['interval'],
                   exchange_length_m=settings['length'],exchange_conductivity_scale=settings['conductivity'],
                   head_transform='pressure_head_from_interface_elevation'))
    yaml_file = result/f'config-r{i}.yml'
    yaml_file.write_text(yaml.safe_dump(config))
    env['SHALE_AQUIFER']=str(source/'aquifer.txt')
    env.update(BENCH_OUTER_CPUS=','.join(map(str,outer_cpus)), BENCH_VIC_CPUS=','.join(map(str,vic_cpus)), OMPI_MCA_plm='isolated', OMPI_MCA_ras='^slurm', OMPI_MCA_btl='self,tcp',
               OMPI_MCA_btl_tcp_if_include='lo', OMPI_MCA_oob_tcp_if_include='lo')
    # The outer world holds the controller and groundwater workers. VIC ranks
    # are spawned into the remaining slots of the same single-node allocation.
    cmd = ['mpiexec','--host',f'localhost:{1+nv+ng}','--bind-to','none',
           '--report-bindings','-n',str(1+ng),sys.executable,'-m','vicmf6.cli','run','-c',str(yaml_file)]
    print(f'{label} repeat {i}/5 on {socket.gethostname()} -> {result}/r{i}.log',flush=True)
    start = time.monotonic()
    with (result/f'r{i}.log').open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    elapsed = time.monotonic()-start
    report = json.loads((run/'diagnostics/run_summary.json').read_text())
    if report['windows'] != settings['windows']:
        raise ValueError(f'Incomplete repeat: {report["windows"]} windows')
    samples.append(dict(repeat=i,wall_s=elapsed,windows=report['windows'],**report['timing_seconds'],
                        applied_m3=report['cumulative']['applied']['net_m3']))
    with (result/'repeats.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=samples[0]);writer.writeheader();writer.writerows(samples)
    import numpy as np
    import pandas as pd
    mapping=pd.read_csv(mf/'mapping.csv')
    heads=np.full((2,len(mapping)),np.nan)
    for model,cells in mapping.groupby('model'):
        dtype=np.dtype([('step','<i4'),('period','<i4'),('pertim','<f8'),('time','<f8'),('label','S16'),('nx','<i4'),('ny','<i4'),('layer','<i4'),('h','<f8',(len(cells),))])
        with (mf/(model.lower()+'.hds')).open('rb') as f:
            f.seek(-2*dtype.itemsize,2)
            h=np.fromfile(f,dtype,2)
        assert (h['time']==366).all() and list(h['layer'])==[1,2]
        heads[:,cells.cell]=h['h'][:,cells.local_cell]
    assert np.isfinite(heads).all()
    np.save(result/'heads.npy',heads)
    shutil.rmtree(run/'vic')
    shutil.rmtree(mf)
    print(f'repeat {i} finished in {elapsed:.2f} s',flush=True)
medians = {k:statistics.median(r[k] for r in samples) for k in samples[0] if k!='repeat'}
(result/'median.json').write_text(json.dumps(medians,indent=2)+'\n')
