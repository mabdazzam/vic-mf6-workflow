"""Frozen 2009–2010 joint targets for deterministic PEST++ IES calibration.

Weights balance objectives; they are not inverse measured error variances.
Use ies_no_noise=true. Absolute well depth retains bias without fitted offsets.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
START, END = '2009-01-01', '2010-12-30'
AREA_M2 = 84170.07126102471
GROUP_SHARES = dict(q_volume=.25, q_low=.25, gw_w1=1/6, gw_w2=1/6, gw_w3=1/6)


def _feature(values, transform):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Every frozen observation-support day needs a finite prediction')
    if transform == 'mean_depth_m':
        return float(values.mean())
    if np.any(values < 0):
        raise ValueError('Discharge cannot be negative')
    depth = values / AREA_M2 * 1000
    if transform == 'mean_flow_mm_day':
        return float(depth.mean())
    if transform == 'mean_log1p_flow':
        return float(np.log1p(depth / .1).mean())
    raise ValueError(f'Unknown observation transform: {transform}')


def generate(root=ROOT):
    """Construct targets from approved daily data; no model output influences selection."""
    root = Path(root)
    obs = pd.read_csv(root/'data/processed/approved_daily_observations.csv',
                      index_col=0, parse_dates=True)
    if obs.index.has_duplicates:
        raise ValueError('Duplicate observation dates')
    obs = obs.reindex(pd.date_range(START, END, freq='D'))
    records = []

    def add(group, source, prediction, transform, begin, end, minimum, sigma):
        values = obs.loc[begin:end, source]
        finite = np.isfinite(values.to_numpy(float))
        values = values.loc[finite]
        if len(values) < minimum:
            return
        target = _feature(values, transform)
        scale = sigma(target) if callable(sigma) else sigma
        records.append(dict(obsname=f'{group}_{begin:%Y%m%d}', obsval=target,
            obgnme=group, sigma=scale, source_column=source,
            simulation_column=prediction, transform=transform,
            window_start=f'{begin:%Y-%m-%d}', window_end=f'{end:%Y-%m-%d}',
            observed_days=len(values), dates=json.dumps(values.index.strftime('%Y-%m-%d').tolist())))

    for begin in pd.date_range(START, END, freq='7D'):
        end = min(begin + pd.Timedelta(days=6), pd.Timestamp(END))
        for well in ('W1', 'W2', 'W3'):
            add('gw_'+well.lower(), well+'_reported_depth_m', well+'_depth_m',
                'mean_depth_m', begin, end, 4, .2)
        add('q_low', 'discharge_m3_day', 'outlet_m3',
            'mean_log1p_flow', begin, end, 4, .5)
    for begin in pd.date_range(START, END, freq='MS'):
        end = min(begin + pd.offsets.MonthEnd(), pd.Timestamp(END))
        minimum = int(np.ceil(.7*((end-begin).days+1)))
        add('q_volume', 'discharge_m3_day', 'outlet_m3',
            'mean_flow_mm_day', begin, end, minimum, lambda q: max(.2*q, .1))
    table = pd.DataFrame(records)
    if set(table.obgnme) != set(GROUP_SHARES):
        raise ValueError('Every calibration group must have observations')
    counts = table.groupby('obgnme').obsname.transform('size')
    table['weight'] = np.sqrt(table.obgnme.map(GROUP_SHARES)/counts)/table.sigma
    if table.obsname.duplicated().any():
        raise ValueError('Duplicate target names')
    return table[['obsname', 'obsval', 'weight', 'obgnme'] +
                 [c for c in table if c not in ('obsname', 'obsval', 'weight', 'obgnme')]]


def predict(runname, root=ROOT, observation_table=None):
    """Apply frozen targets to daily output; never skip missing/failed predictions.

    runname can be a name, an absolute runs/name directory, an analysis/name
    directory, or its simulated_daily.csv. Frozen CSV tables can be supplied.
    """
    root = Path(root)
    path = Path(runname)
    if path.name == 'simulated_daily.csv':
        daily_path = path
    elif path.is_absolute() and path.parent.name in ('runs', 'analysis'):
        daily_path = path.parent.parent/'analysis'/path.name/'simulated_daily.csv'
    else:
        daily_path = root/'analysis'/str(runname)/'simulated_daily.csv'
    if observation_table is None:
        table = generate(ROOT)
    elif isinstance(observation_table, pd.DataFrame):
        table = observation_table
    else:
        table = pd.read_csv(observation_table)
    daily = pd.read_csv(daily_path, index_col=0, parse_dates=True)
    if daily.index.has_duplicates:
        raise ValueError('Duplicate simulated dates')
    result = {}
    for record in table.itertuples(index=False):
        days = pd.DatetimeIndex(json.loads(record.dates))
        if (days < pd.Timestamp(START)).any() or (days > pd.Timestamp(END)).any():
            raise ValueError('Calibration target outside frozen 2009–2010 period')
        values = daily[record.simulation_column].reindex(days)
        try:
            result[record.obsname] = _feature(values, record.transform)
        except ValueError as exc:
            raise ValueError(f'{record.obsname}: {exc}') from exc
    return result


def save(directory, root=ROOT):
    """Save the exact target table and interpretation for deployment."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    table = generate(root)
    table.to_csv(directory/'observations.csv', index=False)
    metadata = dict(period=[START, END], initialization='2008 excluded from objective',
        heldout='2011 excluded here; it was examined previously and is not an untouched validation set.',
        clock='Fixed EST daily means/volumes; last complete simulated EST day is2010-12-30.',
        counts=table.groupby('obgnme').size().to_dict(), group_shares=GROUP_SHARES,
        formula='weight=sqrt(group_share/number_in_group)/sigma; objective=sum(weight*(prediction-target))^2',
        uncertainty='Sigma values are assumed objective scales, not measurement standard deviations or inferred posterior uncertainty. Require ies_no_noise=true for the initial point-calibration ensemble.',
        groundwater=dict(operator='NOAA point_v1 fixed source-plane terrain minus uppermost wet pressure-head proxy; unknown screens/casing/datum remain unresolved. No best-fitting layer or fitted offset.',
            aggregation='Nonoverlapping7day windows anchored2009-01-01, at least4 finite approved days; same dated days used in predictions.',
            sigma_m=.2, bias='Absolute weekly depth includes persistent mean errors. Report alternative reported-well-top reference and layer heads separately.',
            caveat='Pressure head can represent confined conditions; it is not always a resolved free water table. A0.2m scale does not claim datum/screen uncertainty is that small.'),
        streamflow=dict(monthly='Mean daily discharge in mm/day on observed dates only; at least70% calendar-window coverage. This is a volume-related feature, not an infilled full-month total.',
            monthly_sigma='max(20% of observed mean,0.1mm/day), chosen objective scale; no site rating-curve uncertainty estimate claimed.',
            weekly='Mean of daily log(1+Q_mm_day/0.1) on at least4 approved days per7day window; sigma0.5. Includes zero flow without replacing it.',
            dependence='Monthly and weekly groups use overlapping source days and are correlated, as are adjacent groundwater windows. They deliberately emphasize different flow behavior; they are not independent measurements.',
            duplication='No additional seasonal/yearly flow targets; use those only for diagnostics.'),
        spatial_area_m2=AREA_M2,
        selection='Only observation availability determines support. No simulated fit, member-specific filtering or2011 observations select targets.')
    (directory/'observations_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return table
