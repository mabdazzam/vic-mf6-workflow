"""Three controlled post-calibration diagnostics; immutable IES reference."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent
LOCAL=ROOT/'calibration/postcalibration-v1'
REMOTE='/scratch/abdazzam/shale-hills-ies-v1/postcalibration-v1'
CASES=('initialization','annual_lai','no_deep_export')


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def checkpoint(run,destination):
    import numpy as np
    destination.mkdir(parents=True,exist_ok=False)
    state=json.loads((run/'status.json').read_text());assert state['status']=='completed'
    h=np.load(run/'layer_heads.npy',mmap_mode='r')[-1]
    np.save(destination/'heads.npy',h)
    states=list((run/'vic'/f'{state["completed_windows"]-1:06d}').glob('state*.nc'))
    assert len(states)==1
    shutil.copy2(states[0],destination/'vic_state.nc')
    return {'heads':str(destination/'heads.npy'),'vic_state':str(destination/'vic_state.nc')}


def configure(stage,work):
    config=json.loads((stage/'config.json').read_text())
    sys.path.insert(0,str(stage/'source'))
    import model,analyze
    from ies_forward import isolate
    isolate(work,stage/'source')
    model.ROOT=work;analyze.ROOT=work;analyze.dashboard=lambda:None
    model.SOURCE=stage/'source/data/published_model_inputs/input/Complex'
    for k,a in [('bundle_root','BUNDLE'),('native_root','NATIVE'),('vic_executable','VIC_EXE')]:setattr(model,a,Path(config[k]))
    return config,model,analyze


def gate(stage):
    import numpy as np
    import pandas as pd
    import netCDF4 as nc
    config,model,analyze=configure(stage,stage/'gate/work')
    p=config['parameters'];out=stage/'gate';checks={}
    whole=model.run(name='continuous',start='2008-01-01',days=2,hours=3,overrides=p)
    first=model.run(name='split-first',start='2008-01-01',days=1,hours=3,overrides=p)
    cp=checkpoint(first,out/'checkpoint')
    second=model.run(name='split-second',start='2008-01-02',days=1,hours=3,overrides=p,initial_checkpoint=cp)
    h1=np.load(whole/'layer_heads.npy')[-1];h2=np.load(second/'layer_heads.npy')[-1]
    np.testing.assert_allclose(h1,h2,rtol=0,atol=1e-5)
    a=pd.read_csv(whole/'timeseries.csv').iloc[8:];b=pd.read_csv(second/'timeseries.csv')
    for k in ['outlet_m3','OUT_EVAP_m3','OUT_GW_EXCHANGE_m3','deep_export_m3']:
        np.testing.assert_allclose(a[k],b[k],rtol=1e-6,atol=1e-5)
    def last_state(run):
        n=json.loads((run/'status.json').read_text())['completed_windows'];return next((run/'vic'/f'{n-1:06d}').glob('state*.nc'))
    with nc.Dataset(last_state(whole)) as a,nc.Dataset(last_state(second)) as b:
        for k in a.variables:np.testing.assert_allclose(a[k][:],b[k][:],rtol=1e-6,atol=1e-5)
    checks['restart_max_head_difference_m']=float(np.max(abs(h1-h2)))
    for name,overrides,start,initial in [('cycle',p,'2008-01-01',cp),
        ('annual-lai',{**p,'lai_mode':'annual_source'},'2010-06-01',None),
        ('no-deep',{k:v for k,v in p.items() if k!='deep_resistance_length_m'},'2008-01-01',None)]:
        run=model.run(name=name,start=start,days=1,hours=3,overrides=overrides,initial_checkpoint=initial)
        result=analyze.analyze(name);assert result['numerics']['accepted']
        checks[name]=result['numerics']
        if name=='no-deep':assert pd.read_csv(run/'timeseries.csv').deep_export_m3.eq(0).all()
        if name=='annual-lai':assert 'parameters.2010.nc' in (run/'vic/000000/global.txt').read_text()
    save(out/'checks.json',dict(passed=True,checks=checks))


def run_case(stage,case):
    import numpy as np
    import pandas as pd
    assert case in CASES
    assert json.loads((stage/'gate/checks.json').read_text())['passed']
    destination=stage/'cases'/case;destination.mkdir(parents=True,exist_ok=True)
    status={'case':case,'status':'running','started_epoch':time.time(),'job_id':os.environ.get('POSTCAL_JOB_ID')}
    save(destination/'status.json',status)
    config,model,analyze=configure(stage,destination/'work')
    from ies_forward import compact
    from ies_observations import predict
    params=dict(config['parameters']);initial=None
    try:
        if case=='annual_lai':params['lai_mode']='annual_source'
        if case=='no_deep_export':params.pop('deep_resistance_length_m')
        if case=='initialization':
            cycle_rows=[]
            for i in range(2):
                name=f'additional-2008-{i+1}';status['phase']=name;save(destination/'status.json',status)
                run=model.run(name=name,start='2008-01-01',days=366,hours=3,overrides=params,initial_checkpoint=initial)
                result=analyze.analyze(name);assert result['numerics']['accepted']
                cp=checkpoint(run,destination/f'checkpoint-{i+1}')
                saved=destination/name;saved.mkdir()
                for n in ['assessment.json','simulated_daily.csv','annual_water_balance.csv','mf6_budget.csv','coupled_budget.csv']:
                    shutil.copy2(destination/'work/analysis'/name/n,saved/n)
                shutil.copy2(run/'timeseries.csv',saved/'timeseries.csv')
                cycle_rows.append({'cycle':i+1,'end_head_mean_m':float(np.load(cp['heads']).mean()),'numerics':result['numerics']})
                initial=cp
                # Complete restart states and analyzed budgets retained before removing this warmup's large raw outputs.
                shutil.rmtree(run)
            save(destination/'additional_cycles.json',cycle_rows)
        status.update(phase='evaluation-2008-2010');save(destination/'status.json',status)
        run=model.run(name='evaluation',start='2008-01-01',days=1096,hours=3,overrides=params,initial_checkpoint=initial)
        result=analyze.analyze('evaluation');assert result['numerics']['accepted']
        predictions=predict('evaluation',root=destination/'work',observation_table=stage/'observations.csv')
        archive=destination/'archive';compact(run,destination/'work/analysis/evaluation',archive,predictions)
        save(archive/'parameters.json',params)
        targets=pd.read_csv(stage/'observations.csv').set_index('obsname')
        values=pd.Series(predictions).reindex(targets.index);assert np.isfinite(values).all()
        status.update(status='completed',objective=float((((values-targets.obsval)*targets.weight)**2).sum()),
            seconds=time.time()-status['started_epoch'],archive=str(archive),numerics=result['numerics'])
        save(archive/'forward_status.json',status);save(destination/'status.json',status)
        shutil.rmtree(destination/'work')
    except BaseException as e:
        status.update(status='failed',error=str(e),seconds=time.time()-status['started_epoch']);save(destination/'status.json',status);raise


def pull():
    """Read progress and collect only completed, checksum-verified archives."""
    import shlex
    from datetime import datetime, timezone
    from ies_discovery import ssh
    from ies_remote_forward import transfer, verify_archive
    config={'host':'discovery'}
    program=f'''import json,subprocess
from pathlib import Path
p=Path({REMOTE!r})
def read(f):
 try:return json.loads(f.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {{}}
jobs=read(p/'jobs.json');cases={{}}
for name in {CASES!r}:
 folder=p/'cases'/name;s=read(folder/'status.json')
 s['progress']=read(folder/'work/runs'/s.get('phase','evaluation-2008-2010').replace('evaluation-2008-2010','evaluation')/'status.json')
 cases[name]=s
print(json.dumps(dict(jobs=jobs,gate=read(p/'gate/checks.json'),cases=cases,
 accounting=subprocess.check_output(['sacct','-n','-P','-j',','.join(jobs.values()),'--format=JobIDRaw,State,ExitCode,Elapsed'],text=True))))
'''
    state=json.loads(ssh(config,'python3 -c '+shlex.quote(program)))
    out=ROOT/'analysis/postcalibration-v1';out.mkdir(parents=True,exist_ok=True)
    for case,s in state['cases'].items():
        if s.get('status')!='completed':continue
        destination=LOCAL/'results'/case;destination.mkdir(parents=True,exist_ok=True)
        archive=destination/'archive'
        if not archive.exists():
            partial=destination/'archive.partial';partial.mkdir(exist_ok=True)
            transfer(config,REMOTE+'/cases/'+case+'/archive/',str(partial)+'/')
            verify_archive(partial);partial.rename(archive)
        save(destination/'status.json',s)
    state['updated_utc']=datetime.now(timezone.utc).isoformat()
    save(out/'status.json',state)
    if any(s.get('status')=='completed' for s in state['cases'].values()):
        from postcalibration_audit import compare
        compare()
    import importlib
    import gallery
    importlib.reload(gallery).render()
    print(json.dumps(state,indent=2),flush=True)
    return state


def watch():
    import fcntl
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/'monitor.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        lock.write(str(os.getpid()));lock.flush()
        while True:
            try:
                state=pull()
                rows=[line.split('|') for line in state['accounting'].splitlines()]
                states={row[0]:row[1].split()[0] for row in rows if len(row)>1 and row[1]}
                terminal={'COMPLETED','FAILED','TIMEOUT','CANCELLED','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL'}
                if all(states.get(state['jobs'][c],'').split('+')[0] in terminal for c in CASES):return
            except Exception as e:print(f'Monitor will retry: {e}',flush=True)
            time.sleep(180)


def launch_watch():
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/'monitor.log').open('a') as log:
        child=subprocess.Popen([sys.executable,str(ROOT/'run.py'),'postcalibration-watch'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    print(f'Post-calibration monitor PID {child.pid}; log {LOCAL / "monitor.log"}')


def deploy():
    from ies_discovery import ssh,digest
    from ies_remote_forward import transfer
    config={'host':'discovery'}
    payload=LOCAL/'payload'
    if not payload.exists():
        source=payload/'source';source.mkdir(parents=True)
        frozen=ROOT/'calibration/ies/source'
        for p in frozen.glob('*.py'):shutil.copy2(p,source/p.name)
        shutil.copy2(ROOT/'model.py',source/'model.py')
        shutil.copy2(__file__,payload/'postcalibration.py')
        for name in ['data','code','models']:(source/name).symlink_to('/scratch/abdazzam/shale-hills-ies-v1/source/'+name,target_is_directory=True)
        best=json.loads((ROOT/'analysis/ies/final_assessment/summary.json').read_text())['selected']['Final best']
        archive=Path(best['archive']);parameters={**json.loads((archive/'forward_config.json').read_text())['fixed_parameters'],**json.loads((archive/'parameters.json').read_text())}
        save(payload/'config.json',dict(parameters=parameters,baseline_archive=str(archive),baseline_objective=best['phi'],
             bundle_root='/scratch/abdazzam/shale-hills-ies-v1/bundle',native_root='/opt/shale',vic_executable='/opt/shale/bin/vic_image.exe'))
        shutil.copy2(ROOT/'calibration/ies/observations.csv',payload/'observations.csv')
        for name in ['gate',*CASES]:
            folder=payload/('gate' if name=='gate' else 'cases/'+name);folder.mkdir(parents=True)
            command=f'gate {REMOTE}' if name=='gate' else f'case {REMOTE} {name}'
            script=f'''#!/bin/bash
#SBATCH --job-name=sh-post-{name}
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time={'00:20:00' if name=='gate' else '08:00:00'}
#SBATCH --output={REMOTE}/{'gate' if name=='gate' else 'cases/'+name}/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
apptainer exec --bind /scratch/abdazzam/shale-hills-ies-v1:/scratch/abdazzam/shale-hills-ies-v1 /scratch/abdazzam/shale-hills-ies-v1/runtime/shale.sif python3 {REMOTE}/postcalibration.py {command}
'''
            (folder/'job.sh').write_text(script)
        save(payload/'manifest.json',{'files':{str(p.relative_to(payload)):digest(p) for p in payload.rglob('*') if p.is_file()},
            'scope':'Three one-change comparisons against the frozen final-best model. No new calibration or target changes.'})
    ssh(config,f'mkdir -p {REMOTE}')
    transfer(config,str(payload)+'/',REMOTE+'/',upload=True)
    # Idempotent submission on the login node; outcomes are journaled before each sbatch.
    program=f'''import json,subprocess
from pathlib import Path
p=Path({REMOTE!r})
f=p/'jobs.json';d=json.loads(f.read_text()) if f.exists() else {{}}
for name in ['gate','initialization','annual_lai','no_deep_export']:
 if name in d:continue
 folder=p/('gate' if name=='gate' else 'cases/'+name)
 marker=folder/'submission_requested'
 assert not marker.exists(), 'Reconcile ambiguous sbatch before retrying'
 marker.touch()
 cmd=['sbatch','--parsable']
 if name!='gate':cmd.append('--dependency=afterok:'+d['gate'])
 result=subprocess.check_output(cmd+[str(folder/'job.sh')],text=True).strip().split(';')[0]
 assert result.isdecimal()
 d[name]=result
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(f)
print(json.dumps(d))
'''
    import shlex
    result=json.loads(ssh(config,'python3 -c '+shlex.quote(program)))
    save(LOCAL/'jobs.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='deploy':deploy()
    else:
        # Slurm tracks the batch; each coupled model is a separate singleton MPI job.
        os.environ['POSTCAL_JOB_ID']=os.environ.get('SLURM_JOB_ID','local')
        for key in list(os.environ):
            if key.startswith(('PMI_','PMIX_','OMPI_','SLURM_')):os.environ.pop(key,None)
        with tempfile.TemporaryDirectory(prefix='sh-post-',dir='/tmp') as tmp:
            os.environ.update(TMPDIR=tmp,OMPI_MCA_orte_tmpdir_base=tmp)
            try:
                if mode=='gate':gate(Path(sys.argv[2]))
                elif mode=='case':run_case(Path(sys.argv[2]),sys.argv[3])
                else:raise ValueError(mode)
            finally:
                mpi=sys.modules.get('mpi4py.MPI')
                if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized():mpi.Finalize()
