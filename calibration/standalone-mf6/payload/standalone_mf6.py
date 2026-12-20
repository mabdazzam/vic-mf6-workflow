"""Independent native MF6 runs with prescribed recharge and no coupling API."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from postcalibration import save

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / 'calibration/standalone-mf6-v1'
OUT = ROOT / 'analysis/standalone-mf6-v1'
BASE = '/scratch/abdazzam/shale-hills-ies-v1'
REMOTE = BASE + '/standalone-mf6-v1'
NAMES = ('gw_k_scale', 'gw_kv_scale', 'sy', 'bedrock_sy', 'drain_scale', 'deep_resistance_length_m')
BOUNDS = ((.5, 8.), (.189, 5.), (.05, .25), (.005, .035), (.05, 2.), (100., 10000.))


def prepare():
    import pandas as pd
    from ies_discovery import digest
    payload = LOCAL / 'payload'
    if (payload / 'config.json').exists(): return
    record = json.loads((ROOT / 'calibration/paper-case-v1/selection.json').read_text())
    archive = Path(record['baseline_archive'])
    vic = json.loads((ROOT / 'analysis/standalone-vic-v1/status.json').read_text())
    assert vic['status']['status'] == 'completed'
    for name in ('shared', 'source', 'land', 'inputs', 'gate', 'calibrate'):
        (payload / name).mkdir(parents=True, exist_ok=True)
    for name in ('standalone_mf6.py', 'standalone_vic.py', 'postcalibration.py'):
        shutil.copy2(ROOT / name, payload / name)
    for name in ('analyze.py', 'ies_observations.py', 'groundwater_layers.py'):
        shutil.copy2(ROOT / name, payload / 'source' / name)
    for name in ('geometry.npz', 'parameters.nc', 'domain.nc', 'channel_connections.csv'):
        shutil.copy2(archive / 'inputs' / name, payload / 'shared' / name)
    shutil.copy2(archive / 'well_mapping.csv', payload / 'shared/well_mapping.csv')
    shutil.copy2(ROOT / 'data/processed/approved_daily_observations.csv', payload / 'observed.csv')
    targets = pd.read_csv(ROOT / 'calibration/ies-two-well-v1/observations.csv')
    targets = targets[targets.obgnme.isin(('gw_w2', 'gw_w3'))]
    assert targets.window_start.min() >= '2009-01-01' and targets.window_end.max() <= '2010-12-31'
    targets.to_csv(payload / 'observations.csv', index=False)
    native = json.loads((ROOT / 'calibration/standalone-vic-v1/payload/config.json').read_text())
    save(payload / 'land/config.json', native)
    for name in ('shared', 'source'): (payload / 'land' / name).symlink_to('../' + name)
    config = dict(baseline_parameters=record['parameters'], land_parameters=vic['selection']['parameters'],
                  land_evaluation=vic['selection']['evaluation'], mf6_executable='/opt/shale/bin/mf6',
                  workers=16, popsize=8, maxiter=4, seed=20261129, bounds=dict(zip(NAMES, BOUNDS)),
                  setup='Same 625 triangular columns and two groundwater layers as the field application. Native DISV/NPF/STO/DRN/RCHA/OC/IMS; no API package, no libmf6, no coupler.',
                  recharge='Prescribed spatial three-hour ARNO bottom drainage from the selected standalone VIC run, converted mm/interval to m/day. Read from fixed RCHA input; VIC is not executed inside any groundwater evaluation.',
                  period='2008 initialization; 2009–2010 W2/W3 calibration; selected MF6 member continues from its own end-2010 heads through 2011.',
                  comparison='Groundwater-only fitting; W1 and streamflow diagnostic. Outlet = prescribed VIC surface runoff + MF6 channel drainage + seepage; recharge is never added to outlet a second time. Conceptual deep export is separately budgeted. This is a prescribed-recharge standalone MF6 comparator, not an independently observed recharge product.',
                  optimization='Log-parameter differential evolution; 48 members, at most four generations (240 evaluations), no polishing. Same bounds as coupled groundwater calibration. No calibration data from 2011.',
                  source='https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-rcha.html',
                  shared_sha256={p.name: digest(p) for p in (payload / 'shared').iterdir()})
    save(payload / 'config.json', config)
    save(OUT / 'design.json', config)


def inputs(stage):
    import numpy as np
    import pandas as pd
    from standalone_vic import native
    config = json.loads((stage / 'config.json').read_text())
    folder = stage / 'land/run'
    if not (folder / 'OUT_BASEFLOW_mm.npy').exists():
        native(stage / 'land', folder, config['land_parameters'], '2008-01-01', 1461, retain_spatial=True)
    # Reproduce the selected land model before its output becomes prescribed recharge.
    sim = pd.read_csv(folder / 'simulated_daily.csv', index_col=0)
    old = Path(BASE) / 'standalone-vic-v1'
    references = [old / 'evaluations' / config['land_evaluation'], old / 'evaluation-2011']
    for reference in references:
        prior = pd.read_csv(reference / 'simulated_daily.csv', index_col=0)
        prior = prior.loc[prior.q_m3_s.notna()]
        for key in ('q_m3_s', 'OUT_BASEFLOW_m3', 'OUT_RUNOFF_m3'):
            np.testing.assert_allclose(sim.loc[prior.index, key], prior[key], rtol=1e-6, atol=1e-5)
    recharge = np.load(folder / 'OUT_BASEFLOW_mm.npy', mmap_mode='r')
    runoff = np.load(folder / 'OUT_RUNOFF_mm.npy', mmap_mode='r')
    area = np.load(stage / 'shared/geometry.npz')['area']
    assert recharge.shape == runoff.shape == (1461*8, len(area))
    assert np.isfinite(recharge).all() and np.min(recharge) >= -1e-10
    assert np.isfinite(runoff).all() and np.min(runoff) >= -1e-10
    for tag, first, stop in [('calibration', 0, 1096*8), ('evaluation', 1096*8, 1461*8), ('gate', 0, 8*4)]:
        write_recharge(stage / 'shared' / (tag + '.rcha'), recharge[first:stop])
    save(stage / 'inputs/checks.json', dict(passed=True, selected_vic_reproduced=True,
         recharge_m3=float(np.sum(recharge @ area)/1000), surface_runoff_m3=float(np.sum(runoff @ area)/1000),
         windows=len(recharge), cells=len(area), groundwater_feedback=False))


def write_recharge(path, amounts):
    import numpy as np
    with path.open('w') as f:
        f.write('BEGIN OPTIONS\n READASARRAYS\n FIXED_CELL\n SAVE_FLOWS\nEND OPTIONS\n')
        for i, values in enumerate(amounts, 1):
            f.write(f'BEGIN PERIOD {i}\n RECHARGE\n  INTERNAL FACTOR 1.0\n')
            np.savetxt(f, (np.maximum(values, 0) * .001 / .125)[None, :], fmt='%.17g')
            f.write('END PERIOD\n')


def submit(phase):
    import shlex
    from ies_discovery import ssh
    from ies_remote_forward import transfer
    prepare()
    payload = LOCAL / 'payload'
    # Worker updates are safe only before that phase is submitted.
    shutil.copy2(Path(__file__), payload / 'standalone_mf6.py')
    resources = {'inputs': (1, '8G', '01:00:00'), 'gate': (1, '8G', '00:20:00'), 'calibrate': (16, '48G', '12:00:00'), 'recover': (1, '8G', '00:20:00')}
    cpus, mem, wall = resources[phase]
    (payload / phase / 'job.sh').write_text(f'''#!/bin/bash
#SBATCH --job-name=sh-mf6-{phase}
#SBATCH --account=nmsu
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={wall}
#SBATCH --output={REMOTE}/{phase}/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
apptainer exec --bind {BASE}:{BASE} {BASE}/runtime/shale.sif python3 {REMOTE}/standalone_mf6.py {phase} {REMOTE}
''')
    ssh({}, f'mkdir -p {REMOTE}')
    transfer({}, str(payload)+'/', REMOTE+'/', upload=True)
    code = f'''import json,subprocess
from pathlib import Path
p=Path({REMOTE!r});f=p/'jobs.json';d=json.loads(f.read_text()) if f.exists() else {{}};phase={phase!r}
if phase not in d:
 marker=p/phase/'submission_requested';assert not marker.exists(),'Reconcile submission';marker.touch()
 cmd=['sbatch','--parsable'];previous={{'gate':'inputs','calibrate':('recover' if 'recover' in d else 'gate')}}.get(phase)
 if previous:cmd+=['--dependency=afterok:'+d[previous]]
 d[phase]=subprocess.check_output(cmd+[str(p/phase/'job.sh')],text=True).strip().split(';')[0]
 assert d[phase].isdecimal()
 t=f.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(f)
print(json.dumps(d))'''
    jobs = json.loads(ssh({}, 'python3 -c '+shlex.quote(code)))
    save(LOCAL / 'jobs.json', jobs)
    print(jobs)


def native(stage, folder, parameters, start, days, initial=None):
    import flopy
    import numpy as np
    import pandas as pd
    config = json.loads((stage / 'config.json').read_text())
    folder.mkdir(parents=True, exist_ok=False)
    work = folder / 'model'
    save(folder / 'parameters.json', parameters)
    save(folder / 'status.json', dict(status='running', start=start, days=days,
         started_utc=datetime.now(timezone.utc).isoformat()))
    tic = time.monotonic()
    g = np.load(stage / 'shared/geometry.npz')
    n = len(g['area'])
    first = (datetime.fromisoformat(start)-datetime(2008, 1, 1)).days*8
    steps = days*8
    assert first >= 0 and first+steps <= 1461*8
    base = config['baseline_parameters']
    k, kv, sy = (g[key].copy() for key in ('gw_k', 'gw_k33', 'gw_sy'))
    k[0] *= parameters['gw_k_scale']/base['gw_k_scale']
    kv[0] *= parameters['gw_kv_scale']/base['gw_kv_scale']
    sy[0], sy[1] = parameters['sy'], parameters['bedrock_sy']
    assert np.all(sy <= g['gw_porosity'])
    heads = g['initial_layer_heads'] if initial is None else np.load(initial)
    assert heads.shape == (2, n) and np.isfinite(heads).all()
    sim = flopy.mf6.MFSimulation(sim_name='standalone', sim_ws=work, verbosity_level=0)
    sim.simulation_data.float_precision = 17
    flopy.mf6.ModflowTdis(sim, time_units='DAYS', nper=steps, perioddata=[(.125, 1, 1.)]*steps)
    flopy.mf6.ModflowIms(sim, complexity='COMPLEX', outer_maximum=200, inner_maximum=300,
        outer_dvclose=1e-6, inner_dvclose=1e-7, rcloserecord=1e-6, linear_acceleration='BICGSTAB',
        backtracking_number=20, backtracking_tolerance=1.05, backtracking_reduction_factor=.7)
    gwf = flopy.mf6.ModflowGwf(sim, modelname='FLOW', newtonoptions='UNDER_RELAXATION')
    vertices = [(i, *row[1:3]) for i, row in enumerate(g['nodes'])]
    cells = [(i, *g['centers'][i], 3, *g['tri'][i]) for i in range(n)]
    flopy.mf6.ModflowGwfdisv(gwf, nlay=2, ncpl=n, nvert=len(vertices), vertices=vertices,
        cell2d=cells, top=g['interface'], botm=g['gw_botm'], length_units='METERS')
    flopy.mf6.ModflowGwfic(gwf, strt=heads)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=k, k33=kv)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=1, ss=g['gw_ss'], sy=sy, transient={0: True}, save_flows=True)
    channel = pd.read_csv(stage / 'shared/channel_connections.csv')
    drains = [((0, int(r.cell)-1), r.elevation_m,
               r.effective_conductance_m2_day*parameters['drain_scale']/base['drain_scale'])
              for r in channel.itertuples()]
    flopy.mf6.ModflowGwfdrn(gwf, pname='CHANNEL', filename='channel.drn', stress_period_data=drains, save_flows=True)
    flopy.mf6.ModflowGwfdrn(gwf, pname='SEEPAGE', filename='seepage.drn',
        stress_period_data=[((0,i), g['top'][i], g['area'][i]*100.) for i in range(n)], save_flows=True)
    flopy.mf6.ModflowGwfdrn(gwf, pname='DEEP_EXIT', filename='deep_exit.drn',
        stress_period_data=[((1,i), g['gw_botm'][1,i], kv[1,i]*g['area'][i]/parameters['deep_resistance_length_m'])
                           for i in range(n)], save_flows=True)
    flopy.mf6.ModflowGwfrcha(gwf, filename='recharge.rcha', recharge=0., fixed_cell=True, save_flows=True)
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord='flow.hds', budget_filerecord='flow.cbc',
                          saverecord=[('HEAD','ALL'), ('BUDGET','ALL')])
    sim.write_simulation(silent=True)
    rcha = work / 'recharge.rcha'
    rcha.unlink()
    if (first, steps) in ((0, 1096*8), (1096*8, 365*8)):
        rcha.symlink_to(stage / 'shared' / ('calibration.rcha' if first == 0 else 'evaluation.rcha'))
    else:
        recharge = np.load(stage / 'land/run/OUT_BASEFLOW_mm.npy', mmap_mode='r')
        write_recharge(rcha, recharge[first:first+steps])
    assert 'API6' not in (work / 'FLOW.nam').read_text().upper()
    with (folder / 'mf6.log').open('w') as log:
        subprocess.run([config['mf6_executable']], cwd=work, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=21600)
    solve_seconds = time.monotonic()-tic
    save(folder / 'native_completion.json', dict(solve_and_build_seconds=solve_seconds, start=start, days=days))
    return postprocess(stage, folder, start, days, solve_seconds)


def check_budget(volumes):
    """Project numerical criterion: 10 ppm per step, 1 ppm accumulated, 1 L floor."""
    import numpy as np
    v = np.asarray(volumes, dtype=float)
    if v.ndim != 2 or not len(v) or not np.isfinite(v).all():
        raise ValueError('Budget terms must be a finite step-by-package matrix')
    residual = v.sum(axis=1)
    throughput = np.maximum(np.maximum(v, 0).sum(axis=1), -np.minimum(v, 0).sum(axis=1))
    step_limit = .001+1e-5*throughput
    cumulative_limit = .001+1e-6*throughput.sum()
    absolute_limit = .001+1e-5*throughput.sum()
    return dict(passed=bool(np.all(abs(residual) <= step_limit) and
                           abs(residual.sum()) <= cumulative_limit and abs(residual).sum() <= absolute_limit),
                max_residual_m3=float(np.max(abs(residual))),
                worst_step_0based=int(np.argmax(abs(residual))),
                max_error_to_step_limit=float(np.max(abs(residual)/step_limit)),
                cumulative_residual_m3=float(residual.sum()),
                sum_absolute_residual_m3=float(abs(residual).sum()),
                total_throughput_m3=float(throughput.sum()),
                cumulative_limit_m3=float(cumulative_limit),
                absolute_floor_m3=.001, step_relative_tolerance=1e-5,
                cumulative_relative_tolerance=1e-6,
                rationale='Native numerical acceptance only: relative to groundwater throughput, not observations. Require normal MF6 termination and exact prescribed recharge independently.')


def postprocess(stage, folder, start, days, solve_seconds):
    import flopy
    import numpy as np
    import pandas as pd
    tic = time.monotonic()
    config = json.loads((stage/'config.json').read_text())
    work = folder/'model'
    assert 'Normal termination of simulation.' in (folder/'mf6.log').read_text()
    g = np.load(stage/'shared/geometry.npz')
    n, steps = len(g['area']), days*8
    first = (datetime.fromisoformat(start)-datetime(2008,1,1)).days*8
    # Read records sequentially: avoid scanning the entire budget index for every time.
    cbc = flopy.utils.CellBudgetFile(work / 'flow.cbc', precision='double')
    times = np.asarray(cbc.get_times())
    np.testing.assert_allclose(times, np.arange(1, steps+1)*.125, rtol=0, atol=1e-9)
    columns = ('STO-SS', 'STO-SY', 'RCHA', 'CHANNEL', 'SEEPAGE', 'DEEP_EXIT')
    budget = {name: np.zeros(steps) for name in columns}
    counts = {name: 0 for name in columns}
    for i, header in enumerate(cbc.recordarray):
        name = header['text'].decode().strip()
        if name == 'DRN': name = header['paknam2'].decode().strip()
        if name == 'RCH': name = 'RCHA'
        if name not in budget: raise ValueError(f'Unaccounted native budget term {name}')
        a = cbc.get_record(i)
        values = a['q'] if a.dtype.names else a
        assert np.isfinite(values).all()
        if name in ('CHANNEL','SEEPAGE','DEEP_EXIT'): assert np.max(values) <= 1e-9
        step = int(header['kper'])-1
        budget[name][step] += float(np.sum(values))*.125
        counts[name] += 1
    assert all(value == steps for value in counts.values()), counts
    cbc.close()
    budget = pd.DataFrame(budget)
    recharge = np.load(stage / 'land/run/OUT_BASEFLOW_mm.npy', mmap_mode='r')[first:first+steps]
    expected = np.maximum(recharge, 0) @ g['area']/1000
    np.testing.assert_allclose(budget.RCHA, expected, rtol=1e-9, atol=1e-7)
    budget['residual_m3'] = budget[list(columns)].sum(axis=1)
    budget.to_csv(folder / 'native_budget.csv', index_label='step_0based')
    checks = check_budget(budget[list(columns)].to_numpy())
    save(folder / 'budget_checks.json', checks)
    if not checks['passed']: raise ValueError(f'Native MF6 budget failed: {checks}')
    maximum_residual = checks['max_residual_m3']
    hfile = flopy.utils.HeadFile(work / 'flow.hds', precision='double')
    h = hfile.get_alldata().reshape(steps, 2, n)
    hfile.close()
    assert np.isfinite(h).all() and np.max(abs(h)) < 1e20
    np.save(folder / 'final_layer_heads.npy', h[-1])
    wet = np.clip(h-g['gw_botm'], 0, g['gw_layer_tops']-g['gw_botm']) > 1e-4
    layer = np.argmax(wet, axis=1)
    pressure = np.take_along_axis(h, layer[:,None,:], axis=1)[:,0,:]
    pressure[~wet.any(axis=1)] = np.nan
    series = pd.DataFrame(index=pd.date_range(pd.Timestamp(start)+pd.Timedelta(hours=3), periods=steps, freq='3h'))
    series['recharge_m3'] = expected
    runoff = np.load(stage / 'land/run/OUT_RUNOFF_mm.npy', mmap_mode='r')[first:first+steps]
    series['runoff_m3'] = runoff @ g['area']/1000
    for name, column in [('CHANNEL','channel_drain_m3'), ('SEEPAGE','surface_seepage_m3'), ('DEEP_EXIT','deep_export_m3')]:
        series[column] = -budget[name].to_numpy()
    series['outlet_m3'] = series.runoff_m3 + series.channel_drain_m3 + series.surface_seepage_m3
    series['groundwater_storage_change_m3'] = -(budget['STO-SS']+budget['STO-SY']).to_numpy()
    series['budget_residual_m3'] = budget.residual_m3.to_numpy()
    sys.path.insert(0, str(stage / 'source'))
    from analyze import daily_windows, complete_daily_state
    hourly, daily, complete = daily_windows(series, 3)
    mapping = pd.read_csv(stage / 'shared/well_mapping.csv')
    for well in mapping.itertuples():
        depth = well.depth_reference_m-pressure[:,int(well.cell)-1]
        daily[well.well+'_depth_m'] = complete_daily_state(depth, 3, hourly.index)
        series[well.well+'_depth_m'] = depth
    daily.to_csv(folder / 'simulated_daily.csv', index_label='date_EST')
    series.to_csv(folder / 'timeseries.csv', index_label='date_UTC_endpoint')
    months = series.index.to_period('M')
    np.savez_compressed(folder / 'monthly_heads.npz', months=months.unique().astype(str).to_numpy(),
                       heads=np.stack([h[months==m].mean(axis=0) for m in months.unique()]))
    checks = dict(status='completed', seconds=solve_seconds+time.monotonic()-tic, solve_and_build_seconds=solve_seconds,
                  days=days, native_executable=config['mf6_executable'], api_package=False,
                  recharge_m3=float(expected.sum()), max_budget_residual_m3=maximum_residual,
                  cumulative_budget_residual_m3=float(budget.residual_m3.sum()),
                  depth_definition='Fixed reference elevation minus uppermost wet-layer pressure head; confined values are pressure-depth proxies.')
    save(folder / 'status.json', checks)
    # Verified compact outputs retain every budget step, daily wells and monthly maps.
    for name in ('flow.hds', 'flow.cbc'):
        (work / name).unlink()
    return checks


def gate(stage):
    import numpy as np
    import pandas as pd
    assert json.loads((stage / 'inputs/checks.json').read_text())['passed']
    config = json.loads((stage / 'config.json').read_text())
    p = {k: config['baseline_parameters'][k] for k in NAMES}
    a, b, c = (stage / 'gate' / name for name in ('continuous', 'first', 'second'))
    result = native(stage, a, p, '2008-01-01', 4)
    native(stage, b, p, '2008-01-01', 2)
    native(stage, c, p, '2008-01-03', 2, b / 'final_layer_heads.npy')
    x, y = np.load(a/'final_layer_heads.npy'), np.load(c/'final_layer_heads.npy')
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-7)
    flow_a = pd.read_csv(a/'timeseries.csv').iloc[16:].select_dtypes('number').to_numpy()
    flow_b = pd.read_csv(c/'timeseries.csv').select_dtypes('number').to_numpy()
    np.testing.assert_allclose(flow_a, flow_b, rtol=1e-6, atol=1e-5)
    save(stage / 'gate/checks.json', dict(passed=True, prescribed_recharge_budget_verified=True,
         restart_max_head_difference_m=float(np.max(abs(x-y))),
         native_seconds_per_day=result['seconds']/4, max_budget_residual_m3=result['max_budget_residual_m3']))


def recover(stage):
    import re
    from standalone_vic import score
    recovered = []
    for folder in sorted((stage/'evaluations').iterdir()):
        if (folder/'score.json').exists(): continue
        status = json.loads((folder/'status.json').read_text())
        log = (folder/'mf6.log').read_text()
        assert 'Normal termination of simulation.' in log, f'MF6 did not finish: {folder}'
        if (folder/'native_completion.json').exists():
            elapsed = json.loads((folder/'native_completion.json').read_text())['solve_and_build_seconds']
        else:
            duration = re.search(r'Elapsed run time:\s*(.*?)\n', log)[1]
            elapsed = sum(float(value)*{'days':86400, 'hours':3600, 'minutes':60, 'seconds':1}[unit.lower()]
                          for value,unit in re.findall(r'([\d.]+)\s+(Days|Hours|Minutes|Seconds)', duration, re.I))
            assert elapsed > 0
        if not (folder/'simulated_daily.csv').exists():
            postprocess(stage, folder, status['start'], status['days'], elapsed)
        score(stage, folder)
        recovered.append(folder.name)
    save(stage/'recover/checks.json', dict(passed=True, recovered=recovered,
         cached_scores=len(list((stage/'evaluations').glob('*/score.json'))),
         method='Reprocess normally terminated native outputs; no changed heads, recharge or parameters. Restart deterministic optimizer with original seed and cached member scores.'))


def resume():
    import shlex
    from ies_discovery import ssh
    # Preserve the failed submission and its diagnostic record before replacing the job ID.
    code = f'''import json,subprocess,shutil
from pathlib import Path
p=Path({REMOTE!r});f=p/'jobs.json';d=json.loads(f.read_text());old=d['calibrate']
history=p/'calibrate'/('attempt-'+old);assert not history.exists(),'Recovery already prepared; inspect jobs before resubmission'
state=subprocess.check_output(['sacct','-n','-X','-P','-j',old,'--format=State'],text=True).strip().split('|')[0].split()[0]
assert state in ('FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY'),state
assert old not in subprocess.check_output(['squeue','-h','-u','abdazzam','-o','%i'],text=True).split()
history.mkdir()
for name in ('failure.json','submission_requested','job.sh'):
 q=p/'calibrate'/name
 if q.exists():shutil.copy2(q,history/name)
(history/'jobs.json').write_text(json.dumps(d,indent=2))
(history/'status.json').write_text((p/'status.json').read_text())
for name in ('failure.json','submission_requested'):
 q=p/'calibrate'/name
 if q.exists():q.unlink()
d.pop('calibrate');f.write_text(json.dumps(d,indent=2))
(p/'status.json').write_text(json.dumps({{'status':'recovering','previous_job':old}}))
'''
    ssh({}, 'python3 -c '+shlex.quote(code))
    (LOCAL/'payload/recover').mkdir(exist_ok=True)
    submit('recover')
    submit('calibrate')


def decode(x):
    return {k: float(10**v) for k,v in zip(NAMES,x)}


def objective(x):
    from standalone_vic import score
    stage = Path(os.environ['STANDALONE_MF6_STAGE'])
    p = decode(x)
    tag = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    folder = stage / 'evaluations' / tag
    if (folder/'score.json').exists(): return json.loads((folder/'score.json').read_text())['objective']
    if folder.exists(): raise RuntimeError(f'Unfinished MF6 evaluation needs recovery: {folder}')
    native(stage, folder, p, '2008-01-01', 1096)
    return score(stage, folder)


def calibrate(stage):
    import multiprocessing
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    from scipy.optimize import differential_evolution
    assert json.loads((stage / 'gate/checks.json').read_text())['passed']
    config = json.loads((stage/'config.json').read_text())
    os.environ['STANDALONE_MF6_STAGE'] = str(stage)
    bounds = np.log10(BOUNDS)
    x0 = np.log10([config['baseline_parameters'][k] for k in NAMES])
    save(stage/'status.json', dict(status='calibrating', start_utc=datetime.now(timezone.utc).isoformat()))
    generation = 0
    def progress(xk, convergence):
        nonlocal generation
        generation += 1
        save(stage/'generation.json', dict(generation=generation, parameters=decode(xk), convergence=float(convergence)))
    with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
        result = differential_evolution(objective, bounds, x0=x0, popsize=config['popsize'],
            maxiter=config['maxiter'], seed=config['seed'], workers=pool.map,
            updating='deferred', polish=False, callback=progress, tol=.01, atol=0)
    p = decode(result.x)
    tag = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
    save(stage/'selection.json', dict(evaluation=tag, parameters=p, objective=float(result.fun),
         evaluations=int(result.nfev), generations=int(result.nit), optimizer_converged=bool(result.success), message=str(result.message)))
    save(stage/'status.json', dict(status='evaluating_2011', selected=tag))
    native(stage, stage/'evaluation-2011', p, '2011-01-01', 365, stage/'evaluations'/tag/'final_layer_heads.npy')
    save(stage/'status.json', dict(status='completed', selected=tag, evaluations=int(result.nfev)))


def pull():
    import standalone_vic as v
    v.LOCAL, v.OUT, v.REMOTE = LOCAL, OUT, REMOTE
    v.analyze = analyze
    return v.pull()


def analyze():
    import numpy as np
    import pandas as pd
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analyze import metrics
    state = json.loads((OUT/'status.json').read_text())
    if not state.get('best'): return
    folder = LOCAL/'results'/state['best']['evaluation']
    sim = pd.read_csv(folder/'simulated_daily.csv', index_col=0, parse_dates=True)
    later = LOCAL/'results/evaluation-2011/simulated_daily.csv'
    if later.exists():
        other = pd.read_csv(later, index_col=0, parse_dates=True)
        sim = pd.concat([sim.loc[sim.q_m3_s.notna()], other.loc[other.q_m3_s.notna()]])
        assert sim.index.is_unique
    obs = pd.read_csv(ROOT/'data/processed/approved_daily_observations.csv', index_col=0, parse_dates=True)
    area = float(np.load(LOCAL/'payload/shared/geometry.npz')['area'].sum())
    plt.rcParams.update({'font.family':'serif', 'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    rows = []
    for year in (2009,2010,2011):
        s, o = sim.loc[sim.index.year==year], obs.loc[obs.index.year==year]
        if len(s)<10: continue
        fig, axes = plt.subplots(3,1,figsize=(11,8),constrained_layout=True,sharex=True)
        for ax, key in zip(axes, ('Flow','W2','W3')):
            measured = o.discharge_mm_day if key=='Flow' else o[key+'_reported_depth_m']
            calculated = s.q_m3_s*86400*1000/area if key=='Flow' else s[key+'_depth_m']
            pair = pd.concat([measured.rename('o'),calculated.rename('s')],axis=1).dropna()
            rows.append(dict(year=year, variable=key, **metrics(pair.o,pair.s)))
            ax.plot(measured.index,measured,lw=.8,color='.25',label='Observed')
            ax.plot(calculated.index,calculated,lw=.9,color='#286b96',label='Standalone MF6')
            ax.set(ylabel='Streamflow (mm/day)' if key=='Flow' else key+' depth below land (m)')
            if key!='Flow': ax.invert_yaxis()
        axes[0].set_title(f'{year}: standalone groundwater model')
        axes[0].legend(frameon=False)
        for ext in ('png','pdf'): fig.savefig(OUT/f'observed_{year}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'annual_metrics.csv',index=False)


def monitor(action):
    import process_monitor as m
    m.LOCAL, m.REMOTE, m.OUT = LOCAL, REMOTE, OUT
    m.CASES = ('calibrate',)
    m.WATCH_COMMAND = 'standalone-mf6-watch'
    m.pull = pull
    getattr(m,action)()


if __name__ == '__main__':
    phase, stage = sys.argv[1], Path(sys.argv[2])
    try: globals()[phase](stage)
    except BaseException as error:
        save(stage / phase / 'failure.json', dict(error=str(error), type=type(error).__name__))
        raise
