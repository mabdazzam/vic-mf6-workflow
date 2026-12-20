"""Native ARNO VIC baseline, bounded streamflow calibration and 2011 evaluation."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from postcalibration import save

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / 'calibration/standalone-vic-v1'
OUT = ROOT / 'analysis/standalone-vic-v1'
REMOTE = '/scratch/abdazzam/shale-hills-ies-v1/standalone-vic-v1'
NAMES = ('Ds', 'Dsmax', 'Ws', 'infilt', 'soil_k_scale', 'rmin_scale')
BOUNDS = ((.001, .9), (.1, 30.), (.1, .99), (.005, .3), (.3, 3.), (.5, 1.658))
LOG = (True, True, False, True, True, True)
FIELDS = ('OUT_PREC', 'OUT_EVAP', 'OUT_RUNOFF', 'OUT_BASEFLOW', 'OUT_GW_EXCHANGE', 'OUT_WATER_ERROR')


def decode(x):
    return {k: float(10 ** v if log else v) for k, v, log in zip(NAMES, x, LOG)}


def prepare():
    import pandas as pd
    from ies_discovery import digest
    if (LOCAL / 'payload/config.json').exists(): return
    selection = json.loads((ROOT / 'calibration/paper-case-v1/selection.json').read_text())
    archive = Path(selection['baseline_archive'])
    payload = LOCAL / 'payload'
    (payload / 'source').mkdir(parents=True)
    (payload / 'shared').mkdir()
    for name in ('standalone_vic.py', 'postcalibration.py'):
        shutil.copy2(ROOT / name, payload / name)
    for name in ('analyze.py', 'ies_observations.py'):
        shutil.copy2(ROOT / 'calibration/ies-two-well-v1/payload/source' / name, payload / 'source' / name)
    for name in ('domain.nc', 'parameters.nc', 'geometry.npz'):
        shutil.copy2(archive / 'inputs' / name, payload / 'shared' / name)
    targets = pd.read_csv(ROOT / 'calibration/ies-two-well-v1/observations.csv')
    targets = targets[targets.obgnme.isin(('q_volume', 'q_low'))].copy()
    assert targets.window_start.min() >= '2009-01-01' and targets.window_end.max() <= '2010-12-31'
    targets.to_csv(payload / 'observations.csv', index=False)
    shutil.copy2(ROOT / 'data/processed/approved_daily_observations.csv', payload / 'approved_daily_observations.csv')
    config = dict(baseline_parameters=selection['parameters'], vic_executable='/opt/shale/bin/vic_image.exe',
                  forcing_prefix='/scratch/abdazzam/shale-hills-ies-v1/paper-case-v1/gate/work/models/forcing-9d6a41be234b-bdc85d4937c8/forcing.',
                  parameters=list(NAMES), bounds=dict(zip(NAMES, BOUNDS)), logarithmic=dict(zip(NAMES, LOG)),
                  workers=16, seed=20261129, popsize=8, maxiter=4,
                  method='SciPy differential evolution, 48 initial members and up to four generations (240 evaluations), deferred parallel updates, no polishing. Independent ARNO/land calibration; existing frozen flow targets only.',
                  period='2008 initialization, 2009–2010 streamflow fitting. Best member continues from its own state through 2011 after selection.',
                  hydrology='Native ARNO baseflow with every VIC_GW_* environment variable removed. No MF6 execution or groundwater head/supply input. Outlet is area-summed runoff + ARNO baseflow with the same instantaneous small-catchment delivery assumption.',
                  comparison='Flow-only calibration differs from joint coupled calibration; report objectives and effort. 2011 was previously inspected and is an evaluation, not untouched validation. No claim of global optimum.',
                  priors='ARNO Ds/Ws fractions and Dsmax mm/day; c fixed at VIC conventional 2. ARNO ranges are declared broad search bounds, not site measurements. Other three bounds match existing study calibration.',
                  source='https://vic.readthedocs.io/en/master/Documentation/Drivers/Classic/SoilParam/',
                  input_hashes={name: digest(payload / 'shared' / name) for name in ('domain.nc', 'parameters.nc', 'geometry.npz')})
    save(payload / 'config.json', config)
    save(OUT / 'design.json', config)


def native(stage, folder, parameters, start, days, state=None, retain_spatial=False):
    import numpy as np
    import pandas as pd
    import netCDF4 as nc
    config = json.loads((stage / 'config.json').read_text())
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'parameters.json', parameters)
    shutil.copy2(stage / 'shared/parameters.nc', folder / 'parameters.nc')
    base = config['baseline_parameters']
    with nc.Dataset(folder / 'parameters.nc', 'r+') as f:
        for k in ('Ds', 'Dsmax', 'Ws', 'infilt'): f[k][:] = parameters[k]
        f['c'][:] = 2.
        f['Ksat'][:] *= parameters['soil_k_scale'] / base['soil_k_scale']
        f['rmin'][:] *= parameters['rmin_scale'] / base['rmin_scale']
    begin = datetime.fromisoformat(start)
    end = begin + timedelta(days=days)
    lines = ['MODEL_STEPS_PER_DAY 24', 'SNOW_STEPS_PER_DAY 24', 'RUNOFF_STEPS_PER_DAY 24',
             f'STARTYEAR {begin.year}', f'STARTMONTH {begin.month}', f'STARTDAY {begin.day}', 'STARTSEC 0',
             f'NRECS {days * 24}', 'CALENDAR PROLEPTIC_GREGORIAN', 'FULL_ENERGY TRUE', 'FROZEN_SOIL FALSE',
             f'DOMAIN {stage}/shared/domain.nc', 'DOMAIN_TYPE LAT lat', 'DOMAIN_TYPE LON lon',
             'DOMAIN_TYPE MASK mask', 'DOMAIN_TYPE AREA area', 'DOMAIN_TYPE FRAC frac',
             'DOMAIN_TYPE YDIM y', 'DOMAIN_TYPE XDIM x', f'FORCING1 {config["forcing_prefix"]}',
             'FORCE_TYPE AIR_TEMP tas', 'FORCE_TYPE PREC prcp', 'FORCE_TYPE PRESSURE pres',
             'FORCE_TYPE SWDOWN dswrf', 'FORCE_TYPE LWDOWN dlwrf', 'FORCE_TYPE VP vp', 'FORCE_TYPE WIND wind',
             f'PARAMETERS {folder}/parameters.nc', 'SNOW_BAND TRUE', 'BASEFLOW ARNO',
             'JULY_TAVG_SUPPLIED FALSE', 'ORGANIC_FRACT FALSE', 'LAI_SRC FROM_VEGPARAM', 'NODES 3',
             f'RESULT_DIR {folder}', 'OUTFILE hydro', 'AGGFREQ NHOURS 3', 'OUT_FORMAT NETCDF4', 'COMPRESS 1',
             f'STATENAME {folder}/state', f'STATEYEAR {end.year}', f'STATEMONTH {end.month}',
             f'STATEDAY {end.day}', 'STATESEC 0', 'STATE_FORMAT NETCDF4_CLASSIC']
    if state is not None: lines.append(f'INIT_STATE {state}')
    lines += [f'OUTVAR {name} %.10g OUT_TYPE_DOUBLE 1' for name in FIELDS]
    (folder / 'global.txt').write_text('\n'.join(lines) + '\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('VIC_GW_', 'OMPI_', 'PMI_', 'PMIX_', 'SLURM_'))}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    assert not any(k.startswith('VIC_GW_') for k in env)
    save(folder / 'status.json', dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(), start=start, days=days))
    tic = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='sh-arno-', dir='/tmp') as tmp, (folder / 'vic.log').open('w') as log:
        env.update(TMPDIR=tmp, OMPI_MCA_orte_tmpdir_base=tmp)
        subprocess.run([config['vic_executable'], '-g', str(folder / 'global.txt')], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=14400)
    area = np.load(stage / 'shared/geometry.npz')['area']
    blocks, maximum_error = [], 0.
    spatial = {'OUT_BASEFLOW': [], 'OUT_RUNOFF': []} if retain_spatial else {}
    for path in sorted(folder.glob('hydro*.nc')):
        with nc.Dataset(path) as f:
            data = {}
            for name in FIELDS:
                values = np.asarray(f[name][:]).reshape(-1, len(area))
                assert np.isfinite(values).all()
                if name == 'OUT_GW_EXCHANGE': assert np.max(np.abs(values)) < 1e-12
                if name == 'OUT_WATER_ERROR': maximum_error = max(maximum_error, float(np.max(abs(values))))
                if name in spatial: spatial[name].append(values.copy())
                data[name + '_m3'] = values @ area / 1000
            blocks.append(pd.DataFrame(data))
    windows = pd.concat(blocks, ignore_index=True)
    assert len(windows) == days * 8 and maximum_error < 1e-4
    assert windows.OUT_BASEFLOW_m3.sum() > 0, 'Native ARNO must generate positive drainage'
    windows.index = pd.date_range(begin + timedelta(hours=3), periods=days*8, freq='3h')
    windows['outlet_m3'] = windows.OUT_RUNOFF_m3 + windows.OUT_BASEFLOW_m3
    sys.path.insert(0, str(stage / 'source'))
    from analyze import daily_windows
    _, daily, complete = daily_windows(windows, 3)
    daily.loc[~complete, 'outlet_m3'] = np.nan
    daily.to_csv(folder / 'simulated_daily.csv', index_label='date')
    windows.to_csv(folder / 'timeseries.csv', index_label='date_UTC_endpoint')
    states = list(folder.glob('state*.nc'))
    assert len(states) == 1
    shutil.copy2(states[0], folder / 'final_vic_state.nc')
    result = dict(status='completed', seconds=time.monotonic()-tic, max_vic_water_error_mm=maximum_error,
                  groundwater_exchange_m3=0., arno_baseflow_m3=float(windows.OUT_BASEFLOW_m3.sum()), days=days)
    save(folder / 'status.json', result)
    for name, arrays in spatial.items():
        np.save(folder / (name + '_mm.npy'), np.concatenate(arrays))
    # Preserve compact series, inputs, log and restart after checking the full output.
    for path in folder.glob('hydro*.nc'): path.unlink()
    states[0].unlink()
    return result


def score(stage, folder):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(stage / 'source'))
    from ies_observations import predict
    table = pd.read_csv(stage / 'observations.csv').set_index('obsname')
    prediction = pd.Series(predict(folder / 'simulated_daily.csv', observation_table=stage / 'observations.csv'))
    values = prediction.reindex(table.index)
    assert np.isfinite(values).all()
    residual = ((values-table.obsval)*table.weight)**2
    result = dict(objective=float(residual.sum()), groups=residual.groupby(table.obgnme).sum().to_dict())
    save(folder / 'score.json', result)
    return result['objective']


def objective(x):
    stage = Path(os.environ['STANDALONE_STAGE'])
    p = decode(x)
    tag = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    folder = stage / 'evaluations' / tag
    if (folder / 'score.json').exists(): return json.loads((folder / 'score.json').read_text())['objective']
    if folder.exists(): raise RuntimeError(f'Unfinished evaluation needs review: {folder}')
    native(stage, folder, p, '2008-01-01', 1096)
    return score(stage, folder)


def gate(stage):
    import numpy as np
    import pandas as pd
    config = json.loads((stage / 'config.json').read_text())
    p = {**{k: config['baseline_parameters'][k] for k in NAMES[3:]}, 'Ds': .1, 'Dsmax': 10., 'Ws': .8}
    for year in range(2008, 2012): assert Path(config['forcing_prefix'] + str(year) + '.nc').is_file()
    a = stage / 'gate/continuous'
    result = native(stage, a, p, '2008-01-01', 2)
    b, c = stage / 'gate/first', stage / 'gate/second'
    native(stage, b, p, '2008-01-01', 1)
    native(stage, c, p, '2008-01-02', 1, b / 'final_vic_state.nc')
    x = pd.read_csv(a / 'timeseries.csv').iloc[8:].select_dtypes('number').to_numpy()
    y = pd.read_csv(c / 'timeseries.csv').select_dtypes('number').to_numpy()
    np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-5)
    changed = stage / 'gate/arno_change'
    native(stage, changed, {**p, 'Dsmax': 1.}, '2008-01-01', 2)
    bflow = pd.read_csv(changed / 'timeseries.csv').OUT_BASEFLOW_m3.sum()
    assert not np.isclose(bflow, result['arno_baseflow_m3'], rtol=.01)
    save(stage / 'gate/checks.json', dict(passed=True, zero_groundwater_exchange=True,
         arno_parameter_changes_baseflow=True, restart_max_difference_m3=float(np.max(abs(x-y))),
         native_seconds_per_simulated_day=result['seconds']/2))


def calibrate(stage):
    import multiprocessing
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    from scipy.optimize import differential_evolution
    assert json.loads((stage / 'gate/checks.json').read_text())['passed']
    config = json.loads((stage / 'config.json').read_text())
    os.environ['STANDALONE_STAGE'] = str(stage)
    bounds = [(np.log10(lo), np.log10(hi)) if log else (lo, hi) for (lo, hi), log in zip(BOUNDS, LOG)]
    base = {**{k: config['baseline_parameters'][k] for k in NAMES[3:]}, 'Ds': .1, 'Dsmax': 10., 'Ws': .8}
    x0 = [np.log10(base[k]) if log else base[k] for k, log in zip(NAMES, LOG)]
    save(stage / 'status.json', dict(status='calibrating', start_utc=datetime.now(timezone.utc).isoformat()))
    generation = 0
    def progress(xk, convergence):
        nonlocal generation
        generation += 1
        save(stage / 'generation.json', dict(generation=generation, parameters=decode(xk), convergence=float(convergence)))
    with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
        result = differential_evolution(objective, bounds, x0=x0, popsize=config['popsize'],
                    maxiter=config['maxiter'], seed=config['seed'], workers=pool.map,
                    updating='deferred', polish=False, callback=progress, tol=.01, atol=0)
    parameters = decode(result.x)
    tag = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:16]
    save(stage / 'selection.json', dict(evaluation=tag, parameters=parameters, objective=float(result.fun),
         evaluations=int(result.nfev), generations=int(result.nit), optimizer_converged=bool(result.success), message=str(result.message)))
    save(stage / 'status.json', dict(status='evaluating_2011', selected=tag))
    native(stage, stage / 'evaluation-2011', parameters, '2011-01-01', 365,
           stage / 'evaluations' / tag / 'final_vic_state.nc')
    save(stage / 'status.json', dict(status='completed', selected=tag, evaluations=int(result.nfev)))


def deploy():
    import shlex
    from ies_discovery import ssh
    from ies_remote_forward import transfer
    prepare()
    payload = LOCAL / 'payload'
    for phase, cpus, mem, duration in [('gate', 1, '4G', '00:20:00'), ('calibrate', 16, '48G', '12:00:00')]:
        (payload / phase).mkdir(exist_ok=True)
        (payload / phase / 'job.sh').write_text(f'''#!/bin/bash
#SBATCH --job-name=sh-arno-{phase}
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={duration}
#SBATCH --output={REMOTE}/{phase}/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
apptainer exec --bind /scratch/abdazzam/shale-hills-ies-v1:/scratch/abdazzam/shale-hills-ies-v1 /scratch/abdazzam/shale-hills-ies-v1/runtime/shale.sif python3 {REMOTE}/standalone_vic.py {phase} {REMOTE}
''')
    ssh({}, f'mkdir -p {REMOTE}')
    transfer({}, str(payload)+'/', REMOTE+'/', upload=True)
    code = f'''import json,subprocess
from pathlib import Path
p=Path({REMOTE!r});f=p/'jobs.json';d=json.loads(f.read_text()) if f.exists() else {{}}
for phase in ('gate','calibrate'):
 if phase in d:continue
 marker=p/phase/'submission_requested';assert not marker.exists(),'Reconcile ambiguous submission';marker.touch()
 cmd=['sbatch','--parsable']
 if phase=='calibrate':cmd+=['--dependency=afterok:'+d['gate']]
 d[phase]=subprocess.check_output(cmd+[str(p/phase/'job.sh')],text=True).strip().split(';')[0]
 assert d[phase].isdecimal()
 t=f.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(f)
print(json.dumps(d))'''
    jobs = json.loads(ssh({}, 'python3 -c ' + shlex.quote(code)))
    save(LOCAL / 'jobs.json', jobs)
    print(jobs)


def pull():
    import shlex
    import pandas as pd
    from ies_discovery import ssh
    from ies_remote_forward import transfer
    code = f'''import json,subprocess
from pathlib import Path
p=Path({REMOTE!r})
def read(f):
 try:return json.loads(f.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {{}}
rows=[];active=[]
for f in sorted((p/'evaluations').glob('*')):
 s=read(f/'score.json');t=read(f/'status.json')
 if s:rows.append(dict(evaluation=f.name,**s,seconds=t.get('seconds'),parameters=read(f/'parameters.json')))
 elif t:active.append(dict(evaluation=f.name,**t))
jobs=read(p/'jobs.json')
print(json.dumps(dict(jobs=jobs,status=read(p/'status.json'),gate=read(p/'gate/checks.json'),generation=read(p/'generation.json'),
 selection=read(p/'selection.json'),scores=rows,active=active,
 failure=read(p/'calibrate/failure.json') or read(p/'gate/failure.json'),
 accounting=subprocess.check_output(['sacct','-n','-P','-j',','.join(jobs.values()),'--format=JobIDRaw,State,ExitCode,Elapsed'],text=True))))'''
    state = json.loads(ssh({}, 'python3 -c ' + shlex.quote(code)))
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    if state['scores']:
        best = min(state['scores'], key=lambda row: row['objective'])
        destination = LOCAL / 'results' / best['evaluation']
        destination.mkdir(parents=True, exist_ok=True)
        for name in ('simulated_daily.csv', 'timeseries.csv', 'parameters.json', 'status.json', 'score.json'):
            if not (destination / name).exists():
                transfer({}, REMOTE + '/evaluations/' + best['evaluation'] + '/' + name, str(destination / name))
        state['best'] = best
        table = pd.DataFrame([dict(evaluation=r['evaluation'], objective=r['objective'], seconds=r['seconds'],
                                   **r['groups'], **r['parameters']) for r in state['scores']])
        table.to_csv(OUT / 'scores.csv', index=False)
    if state['status'].get('status') == 'completed':
        destination = LOCAL / 'results/evaluation-2011'
        destination.mkdir(parents=True, exist_ok=True)
        for name in ('simulated_daily.csv', 'timeseries.csv', 'parameters.json', 'status.json'):
            if not (destination / name).exists():
                transfer({}, REMOTE + '/evaluation-2011/' + name, str(destination / name))
    save(OUT / 'status.json', state)
    analyze()
    import importlib, gallery
    importlib.reload(gallery).render()
    print(json.dumps({k: state[k] for k in ('updated_utc', 'jobs', 'status', 'gate', 'generation', 'failure')}, indent=2), flush=True)
    print(f'Completed evaluations: {len(state["scores"])}; active: {len(state["active"])}', flush=True)
    return state


def analyze():
    import numpy as np
    import pandas as pd
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analyze import metrics
    state = json.loads((OUT / 'status.json').read_text())
    if not state.get('best'): return
    best = LOCAL / 'results' / state['best']['evaluation']
    sim = pd.read_csv(best / 'simulated_daily.csv', index_col=0, parse_dates=True)
    if (LOCAL / 'results/evaluation-2011/simulated_daily.csv').exists():
        other = pd.read_csv(LOCAL / 'results/evaluation-2011/simulated_daily.csv', index_col=0, parse_dates=True)
        sim = pd.concat([sim.loc[sim.q_m3_s.notna()], other.loc[other.q_m3_s.notna()]])
        assert sim.index.is_unique
    obs = pd.read_csv(ROOT / 'data/processed/approved_daily_observations.csv', index_col=0, parse_dates=True)
    area = float(np.load(LOCAL / 'payload/shared/geometry.npz')['area'].sum())
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    table = pd.read_csv(OUT / 'scores.csv').sort_values('objective', ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    # Hash order is not optimizer chronology; use a distribution until all generations finish.
    ax.plot(np.arange(1, len(table)+1), table.objective, '.', ms=3, color='#286b96')
    ax.set(xlabel='Completed evaluations ranked from worst to best', ylabel='Streamflow objective', title='Standalone VIC calibration')
    for ext in ('png', 'pdf'): fig.savefig(OUT / f'calibration_scores.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    scores = []
    for year in (2009, 2010, 2011):
        a = sim.loc[sim.index.year == year]
        if len(a) < 10: continue
        o = obs.loc[obs.index.year == year]
        pair = pd.concat([o.discharge_mm_day.rename('observed'), (a.q_m3_s*86400*1000/area).rename('simulated')], axis=1).dropna()
        scores.append(dict(year=year, **metrics(pair.observed, pair.simulated)))
        fig, ax = plt.subplots(figsize=(11, 3.5), constrained_layout=True)
        ax.plot(o.index, o.discharge_mm_day, lw=.8, color='.25', label='Observed')
        ax.plot(a.index, a.q_m3_s*86400*1000/area, lw=.9, color='#286b96', label='Native ARNO VIC')
        ax.set(ylabel='Streamflow (mm/day)', title=f'{year} streamflow')
        ax.legend(frameon=False)
        for ext in ('png', 'pdf'): fig.savefig(OUT / f'observed_{year}.{ext}', dpi=180, bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(scores).to_csv(OUT / 'annual_metrics.csv', index=False)


def monitor(action):
    import process_monitor as m
    m.LOCAL, m.REMOTE, m.OUT = LOCAL, REMOTE, OUT
    m.CASES = ('calibrate',)
    m.WATCH_COMMAND = 'standalone-vic-watch'
    m.pull = pull
    getattr(m, action)()


if __name__ == '__main__':
    stage = Path(sys.argv[2])
    try:
        {'gate': gate, 'calibrate': calibrate}[sys.argv[1]](stage)
    except BaseException as error:
        save(stage / (sys.argv[1] + '/failure.json'), dict(error=str(error), type=type(error).__name__))
        raise
