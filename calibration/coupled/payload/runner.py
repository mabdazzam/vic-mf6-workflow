"""Slurm-owned PEST manager and native agents; no SSH or laptop heartbeat."""
import csv
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time


def save(path,data):
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def container(config):
    return ['apptainer','exec','--bind',config['root']+':'+config['root'],config['image']]


def stop(children):
    for child in children:
        if child.poll() is None:child.terminate()
    for child in children:
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()


def model_environment(environment):
    # Independent serial models must not attach to srun's MPI communicator.
    return {key:value for key,value in environment.items()
            if not key.startswith(('SLURM_','PMI_','PMIX_','OMPI_'))}


def native_probe(work):
    import tempfile
    config=json.loads((work.parent/'template/forward_config.json').read_text())
    source=Path(config['source_root']);sys.path.insert(0,str(source))
    from ies_forward import isolate
    import model,analyze
    root=work/'model';isolate(root,source)
    model.ROOT=root;analyze.ROOT=root;analyze.dashboard=lambda:None
    model.SOURCE=source/'data/published_model_inputs/input/Complex'
    for key,attribute in (('bundle_root','BUNDLE'),('native_root','NATIVE'),('vic_executable','VIC_EXE')):
        setattr(model,attribute,Path(config[key]))
    parameters=json.loads((work.parent/'template/parameters.json').read_text())
    with tempfile.TemporaryDirectory(prefix='sh-probe-',dir='/tmp') as mpi_tmp:
        os.environ.update(TMPDIR=mpi_tmp,OMPI_MCA_orte_tmpdir_base=mpi_tmp)
        from mpi4py import MPI
        try:
            if MPI.COMM_WORLD.size!=1:raise RuntimeError('Native evaluation joined an MPI world')
            run=model.run(name='probe',start=config['start'],days=1,hours=config['hours'],
                          overrides={**config['fixed_parameters'],**parameters})
            result=analyze.analyze('probe')
            if not result['numerics']['accepted']:raise RuntimeError('Native probe failed water-budget checks')
            save(work/'result.json',{'passed':True,'mpi_size':MPI.COMM_WORLD.size,
                 'node':socket.gethostname(),'numerics':result['numerics'],
                 'run_status':json.loads((run/'status.json').read_text())})
        finally:
            if not MPI.Is_finalized():MPI.Finalize()


def workers(stage):
    config=json.loads((stage/'config.json').read_text())
    ready=json.loads((stage/'ready.json').read_text())
    cpus=sorted(os.sched_getaffinity(0));rank=int(os.environ['SLURM_PROCID'])
    count=int(os.environ['SLURM_CPUS_PER_TASK'])
    if count<2 or len(cpus)<count:raise RuntimeError('Insufficient assigned worker CPUs')
    cpus=cpus[:count]
    children=[]
    try:
        environment=model_environment(os.environ)
        if not config.get('gate'):
            probe=stage/f'native-probe-{rank:02d}';probe.mkdir()
            with (probe/'probe.log').open('w') as log:
                subprocess.run([sys.executable,config['runner'],'native_probe',str(probe)],
                    env=environment,stdout=log,stderr=log,check=True,timeout=600)
        for index in range(len(cpus)//2):
            work=stage/'workers'/f'{rank:02d}-{index:02d}'
            shutil.copytree(stage/'template',work)
            assigned=cpus[index*2:index*2+2]
            save(work/'agent.json',{'node':socket.gethostname(),'cpus':assigned,'rank':rank})
            with (work/'worker.log').open('w') as log:
                child=subprocess.Popen([config['exe'],'shale_ies.pst','/h',f'{ready["host"]}:{ready["port"]}'],
                    cwd=work,stdout=log,stderr=log,env=environment,
                    preexec_fn=lambda assigned=assigned:os.sched_setaffinity(0,assigned))
            children.append(child)
        codes=[p.wait() for p in children]
        if any(codes):raise RuntimeError(f'PEST agent exits: {codes}')
    finally:stop(children)


def gate_check(stage):
    with (stage/'manager/shale_ies.0.obs.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    expected=json.loads((stage/'gate_expected.json').read_text())
    if len(rows)!=len(expected):raise ValueError('Missing gate realizations')
    for row in rows:
        name=row[next(iter(row))].lower()
        for obs,value in expected[name].items():
            if abs(float(row[obs])-value)>1e-6:raise ValueError('Distributed prediction mismatch')
    used=[p.parent for p in (stage/'workers').glob('*/simulated.dat')]
    nodes={json.loads((p/'agent.json').read_text())['node'] for p in used}
    if len(nodes)<2:raise ValueError('Transport gate did not execute on two nodes')
    return {'passed':True,'nodes':sorted(nodes),'realizations':len(rows)}


def production_check(stage):
    completed=[p for p in (stage/'evaluations').glob('*/forward_status.json')
               if not p.parent.name.endswith('.partial')
               and json.loads(p.read_text()).get('status')=='completed']
    with (stage/'manager/shale_ies.phi.actual.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    if not completed or not rows or int(rows[-1]['total_runs'])<=0:
        raise RuntimeError('PEST exited without successful native evaluations')
    unfinished=[str(p) for p in (stage/'workers').glob('*/forward_status.json')
                if json.loads(p.read_text()).get('status')!='completed']
    if unfinished:raise RuntimeError('PEST exited with failed or unfinished forward evaluations')
    return {'completed_evaluations':len(completed),'pest_total_runs':int(rows[-1]['total_runs'])}


def manager(stage):
    config=json.loads((stage/'config.json').read_text())
    work=stage/'manager';shutil.copytree(stage/'template',work)
    (stage/'workers').mkdir(exist_ok=True);(stage/'evaluations').mkdir(exist_ok=True)
    with socket.socket() as sock:sock.bind(('',0));port=sock.getsockname()[1]
    children=[]
    state={'status':'starting','job_id':os.environ['SLURM_JOB_ID'],
           'node':socket.gethostname(),'started_epoch':time.time(),
           'global_iteration_offset':config.get('iteration_offset',0)}
    try:
        with (work/'manager.log').open('w') as log:
            master=subprocess.Popen(container(config)+[config['exe'],'shale_ies.pst','/h',f':{port}'],
                cwd=work,stdout=log,stderr=log)
        children.append(master);time.sleep(2)
        if master.poll() is not None:raise RuntimeError('PEST manager exited before agents started')
        if config.get('expected_initial_phi'):
            phi=work/'shale_ies.phi.actual.csv'
            for _ in range(30):
                if phi.exists() and len(phi.read_text().splitlines())>1:break
                if master.poll() is not None:raise RuntimeError('Restart initialization failed')
                time.sleep(1)
            with phi.open() as stream:initial=next(csv.DictReader(stream))
            for key,value in config['expected_initial_phi'].items():
                if abs(float(initial[key])-value)>1e-5:
                    raise ValueError(f'Restart objective differs for {key}')
            state['restart_objective_verified']=True
        save(stage/'ready.json',{'host':socket.gethostname(),'port':port,'job_id':state['job_id']})
        command=['srun','--mpi=none','--ntasks='+os.environ['SLURM_NTASKS'],
                 '--cpus-per-task='+os.environ['SLURM_CPUS_PER_TASK'],'--cpu-bind=cores','--kill-on-bad-exit=1']
        step=subprocess.Popen(command+container(config)+['python3',config['runner'],'workers',str(stage)])
        children.append(step);state['status']='running'
        while master.poll() is None:
            state['updated_epoch']=time.time();save(stage/'status.json',state)
            if step.poll() is not None:raise RuntimeError('Agent step ended while manager was active')
            time.sleep(15)
        if master.returncode:raise RuntimeError(f'PEST manager exit {master.returncode}')
        if step.wait(timeout=120):raise RuntimeError('Agent step failed during shutdown')
        if config.get('gate'):state['gate']=gate_check(stage)
        else:state['completion_check']=production_check(stage)
        state['status']='completed'
    except BaseException as error:
        state.update(status='failed',error=str(error));raise
    finally:
        stop(children);state['finished_epoch']=time.time();save(stage/'status.json',state)


def snapshot(stage):
    state=json.loads((stage/'status.json').read_text()) if (stage/'status.json').exists() else {'status':'pending'}
    if (stage/'job_id').exists():state['job_id']=(stage/'job_id').read_text().strip().split(';')[0]
    log=stage/'manager/manager.log'
    if log.exists():
        with log.open('rb') as stream:
            stream.seek(max(0,log.stat().st_size-16000));state['log_tail']=stream.read().decode(errors='replace').replace('\r','\n')
    phi=stage/'manager/shale_ies.phi.actual.csv'
    if phi.exists():
        with phi.open() as stream:
            state['phi']=[{key:row[key] for key in ('iteration','total_runs','mean','min','max')} for row in csv.DictReader(stream)]
    state['evaluations']=[p.name for p in (stage/'evaluations').glob('*')
        if not p.name.endswith('.partial') and (p/'forward_status.json').exists()
        and json.loads((p/'forward_status.json').read_text()).get('status')=='completed']
    state['active']=[]
    for p in (stage/'workers').glob('*/forward_status.json'):
        d=json.loads(p.read_text())
        if state['status']!='running' or d.get('status')!='running':continue
        progress=Path(d['workspace'])/'runs/evaluation/status.json'
        detail=json.loads(progress.read_text()) if progress.exists() else {}
        state['active'].append({'worker':p.parent.name,'date':detail.get('date'),
            'windows':detail.get('completed_windows'),'total':detail.get('total_windows')})
    print(json.dumps(state))


if __name__=='__main__':
    stage=Path(sys.argv[2]).resolve()
    {'manager':manager,'workers':workers,'snapshot':snapshot,'native_probe':native_probe}[sys.argv[1]](stage)
