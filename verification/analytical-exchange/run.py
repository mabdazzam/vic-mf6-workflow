"""Exact nonlinear two-store verification: native VIC exchange + live MF6 API.

This isolates the interface; it does not run VIC's atmospheric/full-column driver.
The exact reference is an integrated closed-form relation, not a fine-step run.
"""
import ctypes
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))

import flopy
from mpi4py import MPI
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

FRAMEWORK = Path(os.environ.get("VICMF6_SRC", REPO.parent / "vic-mf6" / "src")).resolve()
VIC = Path(os.environ.get("VIC_SOURCE", FRAMEWORK.parent / "bundle/components/vic")).resolve() / "vic"
if "MF6_LIBRARY" not in os.environ:
    sys.exit("Set MF6_LIBRARY to the MODFLOW 6 shared library (libmf6.so).")
LIBRARY = Path(os.environ["MF6_LIBRARY"]).resolve()
sys.path.insert(0, str(FRAMEWORK))
from vicmf6.config import Mf6Config
from vicmf6.mf6 import Mf6Runtime

# Synthetic values declared before execution, chosen to keep all limits inactive.
AREA, CAPACITY, S0 = 100., .2, .12  # m², m water, m water
BUBBLE, K, LENGTH, SY = .3, .01, 1., .15  # m, m/day, m, dimensionless
DURATION = 20.
HOURS = [24, 12, 6, 3, 1]


def exact(t, h0):
    """Solve the exact integrated relation for S(t), then use conservation for h."""
    if t == 0:
        return S0, h0
    a = BUBBLE * CAPACITY
    b = S0 + SY * h0
    root = np.sqrt(b*b + 4*SY*a)
    plus, minus = (b+root)/2, (b-root)/2
    if abs(S0-plus) < 1e-14:
        return S0, h0
    alpha, beta = plus/root, -minus/root
    rate = K / (LENGTH * SY)

    def equation(s):
        return (alpha*np.log(abs((s-plus)/(S0-plus)))
                + beta*np.log((s-minus)/(S0-minus)) + rate*t)

    near_equilibrium = np.nextafter(plus, S0)
    s = brentq(equation, *sorted([S0, near_equilibrium]), xtol=1e-14, rtol=1e-14)
    return s, h0+(S0-s)/SY


def compile_kernel():
    source = VIC / "vic_run/src/calc_groundwater_exchange.c"
    shared = VIC / "drivers/shared_all"
    wrapper = OUT / "kernel_wrapper.c"
    wrapper.write_text('''#define _MAIN_
#include <vic_run.h>
double evaluate(double storage_mm, double head_m, int steps) {
    soil_con_struct soil = {0};
    soil.depth[2] = 0.5;
    soil.max_moist[2] = 200.;
    soil.resid_moist[2] = 0.;
    soil.bubble[2] = 30.;
    soil.expt[2] = 5.;
    return calc_groundwater_exchange_head(&soil, 2, storage_mm, 0., 0.,
                                          head_m, 1., 10., 1., steps);
}
''')
    files = [source, shared/'src/vic_log.c', shared/'src/open_file.c', wrapper]
    command = ['gcc', '-O2', '-shared', '-fPIC', '-Wl,-z,defs',
               '-I'+str(VIC/'vic_run/include'), '-I'+str(shared/'include'),
               *map(str, files), '-lm', '-o', str(OUT/'kernel.so')]
    subprocess.run(command, check=True)
    provenance = {"compile_command": command, "files": []}
    inputs = files + [LIBRARY, Path(__file__), FRAMEWORK/'vicmf6/mf6/runtime.py', FRAMEWORK/'vicmf6/config/records.py']
    inputs += sorted((VIC/'vic_run/include').glob('*.h')) + sorted((shared/'include').glob('*.h'))
    for p in inputs:
        provenance['files'].append(dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (OUT/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    shutil.copy2(source, OUT/source.name)
    lib = ctypes.CDLL(str(OUT/'kernel.so'))
    lib.initialize_log()
    lib.evaluate.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int]
    lib.evaluate.restype = ctypes.c_double
    return lib


def check_reference():
    # Independent adaptive integration checks the derivation, not the native solver.
    errors = []
    for h0 in [-.9, -.1, -.5]:
        times = np.linspace(0, DURATION, 81)
        def rhs(t, y):
            q = K/LENGTH*(-BUBBLE*CAPACITY/y[0]-y[1])
            return [-q, q/SY]
        ode = solve_ivp(rhs, [0, DURATION], [S0, h0], method='DOP853',
                        rtol=1e-12, atol=1e-14, t_eval=times)
        assert ode.success
        answer = np.array([exact(t, h0) for t in times]).T
        error = float(np.max(abs(answer-ode.y)))
        assert error < 1e-10, error
        errors.append(dict(initial_head_m=h0, maximum_reference_difference=error))
    return errors


def simulate(lib, direction, hours):
    h0 = {'downward': -.9, 'upward': -.1, 'equilibrium': -.5}[direction]
    dt, steps = hours/24., 24//hours
    count = round(DURATION/dt)
    workspace = OUT / f'{direction}-{hours:02d}h'
    sim = flopy.mf6.MFSimulation(sim_name='analytical', sim_ws=workspace)
    sim.simulation_data.float_precision = 17
    flopy.mf6.ModflowTdis(sim, time_units='DAYS', nper=count, perioddata=[(dt,1,1.)]*count)
    flopy.mf6.ModflowIms(sim, linear_acceleration='BICGSTAB', outer_maximum=100,
                       inner_maximum=100, outer_dvclose=1e-11, inner_dvclose=1e-12,
                       rcloserecord=1e-11)
    gwf = flopy.mf6.ModflowGwf(sim, modelname='FLOW', save_flows=True)
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=1, delr=10., delc=10., top=0., botm=-5.)
    flopy.mf6.ModflowGwfic(gwf, strt=h0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=1.)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=1, ss=0., sy=SY, transient={0:True}, save_flows=True)
    flopy.mf6.ModflowGwfapi(gwf, pname='EXCHANGE', maxbound=1, save_flows=True)
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord='flow.hds', budget_filerecord='flow.cbc',
                         saverecord=[('HEAD','ALL'), ('BUDGET','ALL')])
    sim.write_simulation(silent=True)
    config = Mf6Config(workspace=workspace, library=LIBRARY,
                       simulation_namefile='mfsim.nam', start_time=datetime(2000,1,1),
                       api_packages={'FLOW':'EXCHANGE'}, solution_ids={'FLOW':1},
                       total_time_days=DURATION, time_step_boundaries_days=tuple(np.arange(1,count+1)*dt),
                       max_solve_iterations=100)
    runtime = Mf6Runtime(config, model_name='FLOW', coupled_nodes=[1], logger=logging.getLogger('exact-test'))
    runtime.initialize(MPI.COMM_SELF.py2f())
    s, h, cumulative = S0, h0, 0.
    trace = [dict(direction=direction, interval_hours=hours, time_days=0.,
                  soil_mm=1000*s, exact_soil_mm=1000*s, head_m=h, exact_head_m=h,
                  exchange_m3=0., cumulative_exchange_m3=0., exact_cumulative_exchange_m3=0.,
                  balance_residual_m3=0., api_error_m3_day=0.)]
    try:
        for i in range(count):
            q_mm = lib.evaluate(s*1000, h, steps)
            expected_step = K/LENGTH*(-BUBBLE*CAPACITY/s-h)*dt*1000
            np.testing.assert_allclose(q_mm, expected_step, rtol=1e-12, atol=1e-11)
            # Explicit soil-store update; actual native C law gives its exchange.
            s -= q_mm/1000
            result = runtime.advance_to((i+1)*dt, np.array([q_mm/1000*AREA]), api_tolerance_m3_per_day=1e-9)
            h = float(result.head_m[0])
            assert 0 < s < CAPACITY and -5 < h < 0
            cumulative += q_mm/1000*AREA
            analytical_s, analytical_h = exact((i+1)*dt, h0)
            trace.append(dict(direction=direction, interval_hours=hours, time_days=(i+1)*dt,
                              soil_mm=1000*s, exact_soil_mm=1000*analytical_s, head_m=h,
                              exact_head_m=analytical_h, exchange_m3=q_mm/1000*AREA,
                              cumulative_exchange_m3=cumulative,
                              exact_cumulative_exchange_m3=AREA*(S0-analytical_s),
                              balance_residual_m3=AREA*(s-S0+SY*(h-h0)),
                              api_error_m3_day=result.maximum_api_error_m3_per_day))
    finally:
        runtime.finalize()
    table = pd.DataFrame(trace)
    table.to_csv(workspace/'comparison.csv', index=False)
    maximum = lambda a,b: float(np.max(abs(table[a]-table[b])))
    row = dict(direction=direction, interval_hours=hours,
               max_soil_error_mm=maximum('soil_mm','exact_soil_mm'),
               max_head_error_m=maximum('head_m','exact_head_m'),
               max_cumulative_exchange_error_m3=maximum('cumulative_exchange_m3','exact_cumulative_exchange_m3'),
               max_balance_residual_m3=float(table.balance_residual_m3.abs().max()),
               max_api_error_m3_day=float(table.api_error_m3_day.max()),
               final_exchange_m3=cumulative, exact_final_exchange_m3=table.exact_cumulative_exchange_m3.iloc[-1])
    assert row['max_balance_residual_m3'] < 1e-8
    assert row['max_api_error_m3_day'] < 1e-9
    if direction == 'equilibrium':
        assert row['max_head_error_m'] < 1e-10 and abs(cumulative) < 1e-10
    else:
        assert np.sign(cumulative) == (1 if direction == 'downward' else -1)
    print(json.dumps(row), flush=True)
    return row, table


def plot(summary, traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif', 'font.serif':['Latin Modern Roman','DejaVu Serif'],
                         'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42})
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.7), layout='constrained')
    colors = {'downward':'#0072B2', 'upward':'#D55E00'}
    for direction, color in colors.items():
        d = traces[(traces.direction==direction) & (traces.interval_hours==1)]
        coarse = traces[(traces.direction==direction) & (traces.interval_hours==24)]
        for ax, exact_name, simulated, title, unit in [
            (axes[0,0],'exact_soil_mm','soil_mm','a. Soil-water storage','Water storage (mm)'),
            (axes[0,1],'exact_head_m','head_m','b. Groundwater response','Head relative to soil base (m)')]:
            ax.plot(d.time_days, d[exact_name], color=color, lw=1.5, label=direction.capitalize()+' · exact')
            ax.plot(coarse.time_days, coarse[simulated], color=color, ls='--', lw=.9,
                    marker='o', ms=3, markevery=2, mfc='white', label=direction.capitalize()+' · 24 h')
            ax.set(title=title, xlabel='Time (days)', ylabel=unit)
        selected = summary[summary.direction==direction].sort_values('interval_hours')
        axes[1,0].loglog(selected.interval_hours, selected.max_head_error_m, 'o-', color=color,
                        ms=4, lw=1, label=direction.capitalize())
        axes[1,1].plot(d.time_days, d.exact_cumulative_exchange_m3, color=color, lw=1.5,
                       label=direction.capitalize()+' · exact')
        axes[1,1].plot(coarse.time_days, coarse.cumulative_exchange_m3, '--', color=color, lw=.9,
                       marker='o', ms=3, markevery=2, mfc='white', label=direction.capitalize()+' · 24 h')
    axes[0,0].legend(fontsize=8, frameon=False)
    values = summary[summary.direction=='downward'].sort_values('interval_hours')
    axes[1,0].loglog(values.interval_hours, values.interval_hours*values.max_head_error_m.iloc[0],
                    ':', color='.35', label='First-order slope')
    axes[1,0].set(title='c. Timestep convergence', xlabel='Exchange interval (hours)', ylabel='Maximum head error (m)',
                  xticks=HOURS, xticklabels=list(map(str,HOURS)))
    axes[1,0].legend(fontsize=8, frameon=False)
    axes[1,1].axhline(0, color='.6', lw=.5)
    axes[1,1].set(title='d. Cumulative soil–groundwater transfer', xlabel='Time (days)', ylabel='Signed volume (m³)')
    for ax in axes.flat:
        ax.grid(alpha=.15)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'analytical_exchange.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    reference_checks = check_reference()
    lib = compile_kernel()
    rows, traces = [], []
    for direction in ['downward','upward','equilibrium']:
        for hours in (HOURS if direction != 'equilibrium' else [24]):
            row, trace = simulate(lib, direction, hours)
            rows.append(row); traces.append(trace)
    summary = pd.DataFrame(rows)
    for direction in ['downward','upward']:
        select = summary.direction==direction
        errors = summary.loc[select,'max_head_error_m'].to_numpy()
        intervals = summary.loc[select,'interval_hours'].to_numpy()
        assert np.all(np.diff(errors) < 0)
        orders = np.log(errors[:-1]/errors[1:])/np.log(intervals[:-1]/intervals[1:])
        assert np.all((orders > .8) & (orders < 1.2)), orders
        assert errors[-1] < .001, 'One-hour maximum head error must be below 1 mm'
        summary.loc[select,'order_from_previous'] = np.r_[np.nan, orders]
    summary.to_csv(OUT/'summary.csv', index=False)
    traces = pd.concat(traces, ignore_index=True)
    traces.to_csv(OUT/'traces.csv', index=False)
    plot(summary, traces)
    result = dict(status='passed', cases=len(rows), duration_days=DURATION,
                  area_m2=AREA, capacity_mm=CAPACITY*1000, initial_soil_mm=S0*1000,
                  bubbling_pressure_m=BUBBLE, campbell_exponent=1., vic_expt=5.,
                  conductivity_m_day=K, exchange_length_m=LENGTH, specific_yield=SY,
                  numerical_method='VIC C exchange evaluated at start-of-step states, explicit upper-store update, then production Mf6Runtime API advance',
                  analytical_reference='Exact separated-variable logarithmic relation solved for S by scalar bracketing; no time stepping in reference',
                  reference_algebra_checks=reference_checks,
                  scope='Native VIC exchange kernel and live unconfined MF6 cell; full VIC atmospheric and soil-column driver and MPI controller are outside this test',
                  limits='Synthetic Campbell exponent b=1, fixed conductance, one shared area, no other fluxes, no active availability/saturation limits; not field validation')
    (OUT/'assessment.json').write_text(json.dumps(result, indent=2)+'\n')
    print('PASS: exact nonlinear exchange verification completed.', flush=True)
