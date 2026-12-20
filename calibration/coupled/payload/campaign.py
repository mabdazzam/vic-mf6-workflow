"""Frozen two-well IES campaign using the existing native Slurm runner."""
from pathlib import Path
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

if __name__=='__main__':sys.path.insert(0,str(Path(__file__).resolve().parent/'source'))

from ies_discovery import digest, ssh
from ies_remote_forward import transfer, verify_archive
from postcalibration import save

ROOT=Path(__file__).resolve().parent
LOCAL=ROOT/'calibration/ies-two-well-v1'
OUT=ROOT/'analysis/calibration-next'
BASE='/scratch/abdazzam/shale-hills-ies-v1'
REMOTE=BASE+'/two-well-v1'
CONTROL=ROOT/'calibration/hydrology-soil-v1/results/soil_depth_060/archive'


def prepare():
    import numpy as np
    import pandas as pd
    import pyemu
    from ies_campaign import BOUNDS, EXE
    payload=LOCAL/'payload'
    if payload.exists():raise FileExistsError('Frozen calibration payload already exists')
    for campaign in ('hydrology-meteorology-v1','hydrology-soil-v1'):
        state=json.loads((ROOT/'analysis'/campaign/'status.json').read_text())
        assert all(c.get('status')=='completed' for c in state['cases'].values())
    verify_archive(CONTROL)
    p=json.loads((CONTROL/'inputs/model_assumptions.json').read_text())['parameters']
    p['forcing_directory']=REMOTE+'/forcing'
    fixed={k:v for k,v in p.items() if k not in BOUNDS}
    base={k:p[k] for k in BOUNDS}
    prior=pd.read_csv(LOCAL/'draft/prior_parameters.csv',index_col=0)
    rng=np.random.default_rng(20261128)
    for name,(lo,hi) in BOUNDS.items():
        assert lo<=base[name]<=hi
        sigma=(np.log10(hi)-np.log10(lo))/4
        values=[]
        while len(values)<79:
            draws=rng.normal(np.log10(base[name]),sigma,160)
            values.extend(10**draws[(draws>=np.log10(lo))&(draws<=np.log10(hi))])
        prior[name]=[base[name],*values[:79]]
    production=payload/'production';template=production/'template';template.mkdir(parents=True)
    source=payload/'source';source.mkdir()
    for file in ROOT.glob('*.py'):shutil.copy2(file,source/file.name)
    for name in ('data','code','models'):(source/name).symlink_to(BASE+'/source/'+name,target_is_directory=True)
    (payload/'forcing').mkdir()
    for y in range(2008,2012):
        shutil.copy2(ROOT/f'data/weather/prism-timed-precip/forcing.{y}.nc',payload/f'forcing/forcing.{y}.nc')
    for name in ('parameters.tpl','prior.cov','simulated.ins'):
        shutil.copy2(LOCAL/'draft'/name,template/name)
    prior.to_csv(template/'prior_parameters.csv',float_format='%.17g')
    save(template/'parameters.json',base)
    shutil.copy2(LOCAL/'observations.csv',payload/'observations.csv')
    pst=pyemu.Pst(str(LOCAL/'draft/shale_ies_draft.pst'))
    for name,value in base.items():pst.parameter_data.loc[name,'parval1']=value
    pst.model_command=['python3 '+REMOTE+'/source/ies_forward.py']
    pst.pestpp_options.update(ies_save_binary=True,overdue_resched_fac=1000000,
        overdue_giveup_fac=1000000,overdue_giveup_minutes=360)
    pst.write(str(template/'shale_ies.pst'),version=2)
    forward=dict(source_root=REMOTE+'/source',fixed_parameters=fixed,parameter_bounds=BOUNDS,
        observation_table=REMOTE+'/observations.csv',archive_root=REMOTE+'/production/evaluations',
        start='2008-01-01',days=1096,hours=3,bundle_root=BASE+'/bundle',native_root='/opt/shale',
        vic_executable='/opt/shale/bin/vic_image.exe')
    save(template/'forward_config.json',forward)
    (payload/'bin').mkdir();shutil.copy2(EXE,payload/'bin/pestpp-ies')
    shutil.copy2(ROOT/'ies_hpc_runner.py',payload/'runner.py')
    shutil.copy2(Path(__file__),payload/'campaign.py')
    save(production/'config.json',dict(root=BASE,image=BASE+'/runtime/shale.sif',
        exe=REMOTE+'/bin/pestpp-ies',runner=REMOTE+'/runner.py'))
    reference=pd.read_csv(CONTROL/'inputs/timeseries.csv',nrows=8)
    reference.to_csv(production/'reference_first_day.csv',index=False)
    for name,cpus,tasks,nodes,wall,command in [
        ('gate',2,1,'1','00:20:00',f'apptainer exec --bind {BASE}:{BASE} {BASE}/runtime/shale.sif python3 {REMOTE}/campaign.py gate {REMOTE}'),
        ('production',16,4,'1-4','2-00:00:00',f'python3 {REMOTE}/runner.py manager {REMOTE}/production')]:
        directory=payload/name;directory.mkdir(exist_ok=True)
        (directory/'job.sh').write_text(f'''#!/bin/bash
#SBATCH --job-name=shale-two-well-{name}
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes={nodes}
#SBATCH --ntasks={tasks}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem-per-cpu=2G
#SBATCH --time={wall}
#SBATCH --output={REMOTE}/{name}/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
{command}
''')
    loaded=pyemu.Pst(str(template/'shale_ies.pst'))
    obs=pd.read_csv(payload/'observations.csv').set_index('obsname')
    np.testing.assert_allclose(loaded.observation_data.weight,obs.weight.reindex(loaded.obs_names),rtol=1e-12)
    assert sum(loaded.observation_data.weight>0)==293 and len(loaded.par_names)==10
    assert loaded.control_data.noptmax==4 and prior.shape==(80,10)
    for name,(lo,hi) in BOUNDS.items():assert prior[name].between(lo,hi).all()
    design=dict(status='frozen; ready for native gate and dependent IES',submitted=False,
        model='0.6 m active soil with PRISM timed rain and published nonprecipitation meteorology',
        control=str(CONTROL),base=base,fixed=fixed,parameters=10,ensemble_size=80,updates=4,seed=20261128,
        observations=367,active_observations=293,initialization='2008 rerun for every member',fit='2009–2010',
        evaluation='2011 inspected during model selection; evaluate after calibration, not untouched validation',
        rationale='Storage response, literature-motivated rooting depth and improved calibration/wells support testing this representation in joint calibration. It is not validated: 2011 flow NSE worsened from 0.4924 to 0.3534; winter/spring errors remain.',
        rejected_changes='Internal K doubling gives weak storm improvement and worse 2011 joint behavior. NLDAS yields mixed station/weather and hydrologic results and leaves the storm almost unchanged; retain it as a forcing sensitivity.',
        execution='Slurm-owned manager; 32 independent serial VIC–MF6 evaluations on 64 allocated CPUs and 128 GiB. Each model remains hourly VIC with 3-hour exchange. No model MPI scaling claim.',
        budget='400 nominal full-ensemble evaluations plus adaptive damping tests, retries or early stopping; 48-hour allocation. Approximately 1–2 days if utilization resembles previous runs; not guaranteed.',
        retention='Verified compact archives before raw workspace removal. Completed 4-year controls retain about 27 MiB each; hundreds of evaluations need tens of GiB compact storage, plus live workspaces.',
        uncertainty='Deterministic IES ensemble spread describes optimization, not posterior uncertainty. Conceptual deep export remains bounded and explicitly budgeted; no new sink or observation deletion.',
        checks=['Completed reference passed native budgets','All fixed targets preserved','All 80 starting members within unchanged bounds','Written PEST control reloads with 10 parameters and 293 active observations'],
        files={str(x.relative_to(payload)):digest(x) for x in payload.rglob('*') if x.is_file()})
    save(payload/'design.json',design);save(OUT/'status.json',design)
    print('Frozen 80-member joint calibration; native gate required before IES.')


def gate(stage):
    import numpy as np
    import pandas as pd
    for key in list(os.environ):
        if key.startswith(('SLURM_','PMI_','PMIX_','OMPI_')):os.environ.pop(key,None)
    sys.path.insert(0,str(stage/'source'))
    from ies_hpc_runner import native_probe
    probe=stage/'production/native-gate';probe.mkdir()
    native_probe(probe)
    expected=pd.read_csv(stage/'production/reference_first_day.csv')
    actual=pd.read_csv(probe/'model/runs/probe/timeseries.csv')
    keys=['outlet_m3','soil_storage_m3','OUT_EVAP_m3','OUT_GW_EXCHANGE_m3','deep_export_m3']
    np.testing.assert_allclose(actual[keys],expected[keys],rtol=1e-7,atol=1e-5)
    from ies_forward import read_parameters
    config=json.loads((stage/'production/template/forward_config.json').read_text())
    read_parameters(stage/'production/template/parameters.json',config['parameter_bounds'])
    save(stage/'gate/checks.json',dict(passed=True,maximum_difference_m3=float(np.abs(actual[keys]-expected[keys]).to_numpy().max()),
        checks=['Frozen native model reproduces completed control first day','Native budgets accepted','Real forward parameter parser accepts selected configuration']))


def deploy():
    payload=LOCAL/'payload';config={'host':'discovery'}
    design=json.loads((payload/'design.json').read_text())
    for name,checksum in design['files'].items():assert digest(payload/name)==checksum,name
    ssh(config,f'mkdir -p {REMOTE}')
    transfer(config,str(payload)+'/',REMOTE+'/',upload=True)
    program=f'''from pathlib import Path
import json,subprocess,hashlib
p=Path({REMOTE!r})
d=json.loads((p/'design.json').read_text())
for name,value in d['files'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==value,name
f=p/'jobs.json';jobs=json.loads(f.read_text()) if f.exists() else {{}}
for name in ('gate','production'):
 if name in jobs:continue
 marker=p/name/'submission_requested';assert not marker.exists(),'Reconcile ambiguous submission first';marker.touch()
 cmd=['sbatch','--parsable']
 if name=='production':cmd+=['--dependency=afterok:'+jobs['gate']]
 job=subprocess.check_output(cmd+[str(p/name/'job.sh')],text=True).strip().split(';')[0];assert job.isdecimal()
 jobs[name]=job;temp=f.with_suffix('.tmp');temp.write_text(json.dumps(jobs));temp.replace(f)
 (p/name/'job_id').write_text(job)
print(json.dumps(jobs))
'''
    jobs=json.loads(ssh(config,'python3 -c '+shlex.quote(program),timeout=180))
    save(LOCAL/'jobs.json',jobs);design.update(submitted=True,status='native gate and dependent calibration submitted',jobs=jobs)
    save(OUT/'status.json',design);print(jobs)


def pull():
    import pandas as pd
    config={'host':'discovery'}
    snapshot=json.loads(ssh(config,f'python3 {REMOTE}/runner.py snapshot {REMOTE}/production'))
    jobs=json.loads((LOCAL/'jobs.json').read_text())
    snapshot['accounting']=ssh(config,'sacct -n -P -j '+','.join(jobs.values())+' --format=JobIDRaw,State,ExitCode,Elapsed')
    snapshot['gate']=json.loads(ssh(config,f'cat {REMOTE}/gate/checks.json 2>/dev/null || echo "{{}}"'))
    targets=pd.read_csv(LOCAL/'observations.csv').set_index('obsname');scores=[]
    for name in snapshot['evaluations']:
        final=LOCAL/'evaluations'/name
        if not final.exists():
            partial=final.with_name(name+'.partial');partial.mkdir(parents=True,exist_ok=True)
            transfer(config,REMOTE+'/production/evaluations/'+name+'/',str(partial)+'/')
            verify_archive(partial);partial.rename(final)
        pred=pd.read_csv(final/'observations.csv').set_index('obsname').value.reindex(targets.index)
        if pred.isna().any():raise ValueError('Incomplete evaluation targets')
        error=((pred-targets.obsval)*targets.weight)**2
        scores.append(dict(evaluation=name,objective=float(error.sum()),**error.groupby(targets.obgnme).sum().to_dict()))
    table=pd.DataFrame(scores)
    if len(table):table.to_csv(OUT/'evaluation_scores.csv',index=False)
    snapshot.update(updated_epoch=time.time(),jobs=jobs)
    save(OUT/'live.json',snapshot)
    if len(table):
        os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        table=table.sort_values('evaluation')
        plt.rcParams.update({'font.family':'serif','font.size':10})
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        ax.scatter(range(1,len(table)+1),table.objective,s=9,color='.65',label='Completed evaluation')
        ax.plot(range(1,len(table)+1),table.objective.cummin(),lw=1,color='#286b96',label='Best in start-time order')
        ax.axhline(3.365755235642723,color='.3',ls='--',lw=.8,label='Selected control')
        ax.set(xlabel='Evaluations ordered by start timestamp',ylabel='Weighted objective',title='Joint calibration progress')
        ax.legend(frameon=False,fontsize=8)
        for ext in ('png','pdf'):fig.savefig(OUT/f'progress.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    import gallery
    gallery.render()
    print(json.dumps({k:snapshot.get(k) for k in ('status','job_id','jobs','gate','accounting')},indent=2))
    return snapshot


def watch():
    import fcntl
    with (LOCAL/'monitor.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        lock.write(str(os.getpid()));lock.flush()
        while True:
            try:
                state=pull()
                terminal={'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL'}
                rows={r.split('|')[0]:r.split('|')[1].split()[0] for r in state['accounting'].splitlines() if '|' in r}
                if rows.get(state['jobs']['production']) in terminal:return
            except Exception as error:print('Collector will retry:',error,flush=True)
            time.sleep(300)


def launch():
    with (LOCAL/'monitor.log').open('a') as log:
        p=subprocess.Popen([sys.executable,str(ROOT/'run.py'),'recalibration-watch'],stdin=subprocess.DEVNULL,
            stdout=log,stderr=log,start_new_session=True)
    print(f'Calibration collector PID {p.pid}')


if __name__=='__main__':gate(Path(sys.argv[2]))
