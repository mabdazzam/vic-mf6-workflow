"""Isolated PEST++ forward evaluation with verified compact retention."""
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid
import tempfile

import netCDF4 as nc
import numpy as np
import pandas as pd

PARAMETERS=('infilt','soil_k_scale','rmin_scale','gw_k_scale','gw_kv_scale',
            'sy','drain_scale','exchange_scale','bedrock_sy','deep_resistance_length_m')
STATES={'OUT_SOIL_MOIST','OUT_SWE','OUT_WDEW','OUT_SNOW_CANOPY'}


def write_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_parameters(path,bounds):
    values=json.loads(Path(path).read_text())
    if set(values)!=set(PARAMETERS) or set(bounds)!=set(PARAMETERS):
        raise ValueError('Exactly the ten frozen physical parameter names and bounds are required')
    for name,value in values.items():
        lower,upper=bounds[name]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or lower<=0:
            raise ValueError(f'{name}: value is nonfinite or outside frozen physical bounds')
        # PEST's log transform and template serialization can move a bound by a few ulps.
        tolerance=32*np.finfo(float).eps*max(abs(lower),abs(upper))
        if value<lower-tolerance or value>upper+tolerance:
            raise ValueError(f'{name}: value is nonfinite or outside frozen physical bounds')
        values[name]=min(upper,max(lower,value))
    return values


def isolate(root,source):
    """Link immutable inputs; forcing-cache creation stays local to this evaluation."""
    root.mkdir(parents=True,exist_ok=False)
    for directory in ('runs','analysis','models'):(root/directory).mkdir()
    for name in ('data','code'):(root/name).symlink_to(source/name,target_is_directory=True)
    for path in source.glob('*.py'):(root/path.name).symlink_to(path)
    for folder in (source/'models').glob('forcing*'):
        if folder.is_dir():
            target=root/'models'/folder.name;target.mkdir()
            for path in folder.glob('forcing.*.nc'):(target/path.name).symlink_to(path)


def retain_inputs(run,target):
    target.mkdir(parents=True,exist_ok=True)
    for path in run.iterdir():
        if path.is_file() and path.suffix in ('.json','.csv'):
            shutil.copy2(path,target/path.name)
    for name in ('geometry.npz','domain.nc','parameters.nc'):
        if (run/name).exists():shutil.copy2(run/name,target/name)
    for path in run.glob('parameters.*.nc'):shutil.copy2(path,target/path.name)
    if (run/'code').exists():shutil.copytree(run/'code',target/'code')
    if (run/'mf6').exists():
        dest=target/'mf6-inputs';dest.mkdir()
        for path in (run/'mf6').rglob('*'):
            if not path.is_file() or path.suffix in ('.cbc','.hds','.lst','.log','.grb'):continue
            relative=path.relative_to(run/'mf6');out=dest/relative;out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,out)


def monthly_spatial(run,target,dates):
    """Window flux sums and state means; keep final states separately for restart."""
    labels=(pd.DatetimeIndex(dates)-pd.Timedelta(nanoseconds=1)).to_period('M')
    months=labels.unique();groups=[np.flatnonzero(labels==month) for month in months]
    arrays={'month':np.array([str(m) for m in months]),'window_count':np.array([len(i) for i in groups])}
    for filename in ('heads.npy','layer_heads.npy','water_table_heads.npy'):
        path=run/filename
        if not path.exists():continue
        values=np.load(path,mmap_mode='r')
        if len(values)!=len(dates):raise ValueError(f'{filename}: incomplete spatial coverage')
        # Plain mean preserves missing dry-column proxy values instead of filling them.
        arrays[filename[:-4]+'_mean']=np.stack([np.mean(values[index],axis=0) for index in groups])
        np.save(target/('final_'+filename),values[-1])
    with nc.Dataset(run/'fields.nc') as fields:
        for name,variable in fields.variables.items():
            if variable.shape[0]!=len(dates):raise ValueError(f'{name}: incomplete field coverage')
            aggregate=[]
            for index in groups:
                block=variable[index]
                if np.ma.getmaskarray(block).any() or not np.isfinite(block).all():
                    raise ValueError(f'{name}: missing spatial records')
                aggregate.append(np.mean(block,axis=0) if name in STATES else np.sum(block,axis=0))
            arrays[name+('_mean_mm' if name in STATES else '_sum_mm')]=np.stack(aggregate)
    np.savez_compressed(target/'monthly_spatial.npz',**arrays)
    return len(months)


def compact(run,analysis,target,predictions):
    """Commit verified compact artifacts before the caller removes any raw outputs."""
    status=json.loads((run/'status.json').read_text())
    assessment=json.loads((analysis/'assessment.json').read_text())
    if status.get('status')!='completed' or not assessment.get('complete') or not assessment.get('numerics',{}).get('accepted'):
        raise ValueError('Only complete numerically accepted runs can enter successful compact retention')
    rows=pd.read_csv(run/'timeseries.csv')
    count=status['total_windows']
    if len(rows)!=count or status['completed_windows']!=count or not count:
        raise ValueError('Run does not cover every expected coupling window')
    if not predictions or not np.isfinite(list(predictions.values())).all():
        raise ValueError('Finite nonempty observation predictions required before raw cleanup')
    dates=pd.DatetimeIndex(pd.to_datetime(rows.date))
    if not dates.is_unique or not dates.is_monotonic_increasing or (len(dates)>1 and not np.all(np.diff(dates.asi8)==status['coupling_hours']*3600*10**9)):
        raise ValueError('Missing or duplicate coupling windows')
    pending=target.with_name(target.name+'.partial');pending.mkdir(parents=True,exist_ok=False)
    retain_inputs(run,pending/'inputs')
    for name in ('simulated_daily.csv','mf6_budget.csv','coupled_budget.csv','annual_water_balance.csv','assessment.json','well_mapping.csv'):
        path=analysis/name
        if not path.exists():raise ValueError(f'Required compact analysis missing: {name}')
        shutil.copy2(path,pending/name)
    for name in ('mf6_budget.csv','coupled_budget.csv'):
        if len(pd.read_csv(pending/name))!=count:raise ValueError(f'{name}: incomplete compact coverage')
    months=monthly_spatial(run,pending,dates)
    states=list((run/'vic'/f'{count-1:06d}').glob('state*.nc'))
    if len(states)!=1:raise ValueError('Expected one final VIC restart state')
    shutil.copy2(states[0],pending/'final_vic_state.nc')
    pd.Series(predictions,name='value').rename_axis('obsname').to_csv(pending/'observations.csv')
    (pending/'simulated.dat').write_text(''.join(f'{name} {value:.17g}\n' for name,value in predictions.items()))
    metadata={'status':'complete','windows':count,'months':months,'first_endpoint':str(dates[0]),'last_endpoint':str(dates[-1]),
              'observation_count':len(predictions),'aggregation':'UTC monthly sums for window fluxes; mean soil/snow/canopy and pressure-head states. Dry-column proxy NaNs are preserved. Final layer heads and VIC state are retained separately.',
              'files':{str(p.relative_to(pending)):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in pending.rglob('*') if p.is_file()}}
    write_json(pending/'manifest.json',metadata)
    for name,record in metadata['files'].items():
        path=pending/name
        if path.stat().st_size!=record['bytes'] or digest(path)!=record['sha256']:raise ValueError('Compact archive verification failed')
    if target.exists():raise FileExistsError(target)
    pending.rename(target)
    return metadata


def failure_diagnostics(work,target,error):
    """Keep model inputs and bounded log tails, never partial outputs as successes."""
    target.mkdir(parents=True,exist_ok=False)
    run=work/'runs'/'evaluation'
    if run.exists():retain_inputs(run,target/'inputs')
    for path in [work/'evaluation.log',*(run/'mf6').glob('*.lst')]:
        if path.exists():
            with path.open('rb') as stream:
                stream.seek(max(0,path.stat().st_size-256*1024))
                (target/(path.name+'.tail')).write_bytes(stream.read())
    # Retain the actual VIC error and its inputs before removing failed raw outputs.
    for folder in sorted((run/'vic').glob('[0-9]*'))[-2:]:
        destination=target/('vic-'+folder.name);destination.mkdir()
        for name in ('global.txt','vic.log'):
            path=folder/name
            if path.exists():
                with path.open('rb') as stream:
                    stream.seek(max(0,path.stat().st_size-256*1024))
                    (destination/name).write_bytes(stream.read())
    write_json(target/'failure.json',{'status':'failed','error':str(error),'traceback':traceback.format_exc(),
                                   'policy':'Inputs and up to 256 KiB per log retained; partial heavy outputs are not accepted results.'})


def run(config_path='forward_config.json',parameter_path='parameters.json'):
    cwd=Path.cwd()
    output=cwd/'simulated.dat';output.unlink(missing_ok=True)
    config=json.loads(Path(config_path).read_text())
    parameters=read_parameters(parameter_path,config['parameter_bounds'])
    unfinished=list((cwd/'.forward').glob('*'))
    if unfinished:
        raise RuntimeError(f'Previous evaluation workspace requires recovery before reuse: {unfinished}')
    source=Path(config.get('source_root',Path(__file__).resolve().parent)).resolve()
    evaluation=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:12]
    work=cwd/'.forward'/evaluation
    archive=Path(config.get('archive_root',cwd/'evaluations')).resolve()/evaluation
    progress={'evaluation':evaluation,'status':'running','workspace':str(work),'archive':str(archive),
              'parameters':parameters,'started_utc':datetime.now(timezone.utc).isoformat()}
    write_json(cwd/'forward_status.json',progress)
    isolate(work,source)
    write_json(work/'parameters.json',parameters);write_json(work/'forward_config.json',config)
    import model
    import analyze
    import ies_observations
    model.ROOT=work;analyze.ROOT=work
    model.SOURCE=source/'data/published_model_inputs/input/Complex'
    for key,attribute in (('bundle_root','BUNDLE'),('native_root','NATIVE'),('vic_executable','VIC_EXE')):
        if key in config:setattr(model,attribute,Path(config[key]).resolve())
    analyze.dashboard=lambda:None
    clock=time.monotonic()
    try:
        with (work/'evaluation.log').open('w',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
            runpath=model.run(name='evaluation',start=config.get('start','2008-01-01'),days=config.get('days',1096),hours=config.get('hours',3),
                              overrides={**config['fixed_parameters'],**parameters})
            result=analyze.analyze('evaluation')
            if not result['numerics']['accepted']:raise RuntimeError('Forward evaluation failed numerical acceptance')
            predictions=ies_observations.predict('evaluation',root=work,observation_table=config['observation_table'])
            metadata=compact(runpath,work/'analysis/evaluation',archive,predictions)
        shutil.copy2(work/'parameters.json',archive/'parameters.json')
        shutil.copy2(work/'forward_config.json',archive/'forward_config.json')
        shutil.copy2(archive/'simulated.dat',output)
        progress.update(status='completed',seconds=time.monotonic()-clock,retained_bytes=sum(p.stat().st_size for p in archive.rglob('*') if p.is_file()),observation_count=metadata['observation_count'])
        write_json(archive/'forward_status.json',progress)
        # Each workspace is newly created here; shared source directories are symlinks.
        shutil.rmtree(work)
        write_json(cwd/'forward_status.json',progress)
        return progress
    except BaseException as error:
        failed=archive.with_name(archive.name+'-failed')
        failure_diagnostics(work,failed,error)
        progress.update(status='failed',seconds=time.monotonic()-clock,error=str(error),archive=str(failed))
        write_json(cwd/'forward_status.json',progress)
        shutil.rmtree(work)
        partial=archive.with_name(archive.name+'.partial')
        if partial.exists():shutil.rmtree(partial)
        raise


if __name__=='__main__':
    # Isolate the MF6/mpi4py parent too; VIC creates its own directory per window.
    with tempfile.TemporaryDirectory(prefix='sh-mf6-',dir='/tmp') as mpi_tmp:
        os.environ.update(TMPDIR=mpi_tmp,OMPI_MCA_orte_tmpdir_base=mpi_tmp)
        try:
            print(json.dumps(run(),indent=2))
        finally:
            mpi=sys.modules.get('mpi4py.MPI')
            if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized():
                mpi.Finalize()
