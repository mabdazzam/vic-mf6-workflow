"""Observed comparison, native budgets and figures for actual Shale Hills runs."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point, Polygon
from pyproj import Transformer
import flopy


def metrics(obs,sim):
    ok=np.isfinite(obs)&np.isfinite(sim);obs=np.asarray(obs)[ok];sim=np.asarray(sim)[ok]
    if len(obs)<3:return {'n':int(len(obs))}
    variance=np.sum((obs-obs.mean())**2)
    return dict(n=len(obs),rmse=float(np.sqrt(np.mean((sim-obs)**2))),bias=float(np.mean(sim-obs)),
        nse=float(1-np.sum((sim-obs)**2)/variance) if variance>0 else None,
        correlation=float(np.corrcoef(obs,sim)[0,1]) if obs.std()>0 and sim.std()>0 else None,
        centered_rmse=float(np.sqrt(np.mean(((sim-sim.mean())-(obs-obs.mean()))**2))))


def load_layer_outputs(run, geometry, count):
    """Require complete paired outputs for an explicitly layered groundwater run."""
    layered='gw_layer_tops' in geometry and 'gw_botm' in geometry
    files=[run/'layer_heads.npy',run/'water_table_heads.npy']
    if not layered:
        if any(path.exists() for path in files):
            raise ValueError('Layer head outputs lack groundwater layer geometry')
        return None,None
    heads=np.load(files[0],mmap_mode='r')[:count]
    proxy=np.load(files[1],mmap_mode='r')[:count]
    shape=geometry['gw_botm'].shape
    if shape[0]!=2 or heads.shape!=(count,*shape) or proxy.shape!=(count,shape[1]):
        raise ValueError('Layer head, pressure-proxy and geometry shapes disagree')
    if not np.all(np.isfinite(heads)&(np.abs(heads)<1e20)):
        raise ValueError('Invalid layer heads cannot be used as well observations')
    if np.any(np.isinf(proxy)) or np.any(np.abs(proxy[np.isfinite(proxy)])>=1e20):
        raise ValueError('Invalid pressure-head proxy')
    return heads,proxy


def layer_well_diagnostics(heads, tops, bottoms, saved_proxy):
    """Diagnose the uppermost wet layer without assigning an observed well screen."""
    wet=np.clip(heads-bottoms,0,tops-bottoms)>1e-4
    any_wet=wet.any(axis=1)
    index=np.argmax(wet,axis=1)
    pressure=np.where(any_wet,heads[np.arange(len(heads)),index],np.nan)
    np.testing.assert_allclose(pressure,saved_proxy,rtol=0,atol=1e-10,equal_nan=True)
    confined=any_wet&(pressure>tops[index])
    return dict(pressure=pressure,resolved_water_table=np.where(any_wet&~confined,pressure,np.nan),
                upper_dry=~wet[:,0],column_dry=~any_wet,confined=confined,
                uppermost_wet_layer_0based=np.where(any_wet,index,-1))


def complete_daily_state(values,hours,index):
    series=pd.Series(np.repeat(values,hours),index=index)
    # Missing dry-column heads must not disappear into a partial daily mean.
    return series.resample('D').mean().where(series.resample('D').count().eq(24))


DRN_VOLUMES={'CHANNEL':'channel_drain_m3','SEEPAGE':'surface_seepage_m3','DEEP_EXIT':'deep_export_m3'}


def native_budget(cbc):
    """Retain all native drainage in mass balance, with its destination explicit."""
    headers=cbc.recordarray
    drain=headers[np.char.strip(headers['text'].astype(str))=='DRN']
    packages=set(np.char.strip(drain['paknam2'].astype(str)))
    unknown=packages-set(DRN_VOLUMES)
    if unknown:
        raise ValueError(f'Unrecognized DRN destinations: {sorted(unknown)}')
    terms=[];previous=0.
    for t in cbc.get_times():
        row={'time_days':t,'dt_days':t-previous};previous=t
        for key in ['STO-SS','STO-SY','DRN','API']:
            data=cbc.get_data(totim=t,text=key)
            row[key]=float(sum(np.asarray(a['q'] if a.dtype.names else a).sum() for a in data))
        for package in DRN_VOLUMES:
            data=cbc.get_data(totim=t,text='DRN',paknam2=package) if package in packages else []
            if any(np.any(~np.isfinite(a['q'])) or np.any(a['q']>1e-9) for a in data):
                raise ValueError(f'{package}: invalid or inward DRN flow at {t}')
            row[package]=float(sum(a['q'].sum() for a in data))
        np.testing.assert_allclose(sum(row[p] for p in DRN_VOLUMES),row['DRN'],rtol=1e-12,atol=1e-9)
        row['residual_m3']=sum(row[k] for k in ['STO-SS','STO-SY','DRN','API'])*row['dt_days']
        terms.append(row)
    return pd.DataFrame(terms)


def drainage_volume_errors(d,budget):
    """Verify each exported volume against its own native package, never outlet Q."""
    np.testing.assert_allclose(d.elapsed_days,budget.time_days,rtol=0,atol=1e-10)
    errors={}
    for package,column in DRN_VOLUMES.items():
        volume=d[column].to_numpy() if column in d else np.zeros(len(d))
        if not np.all(np.isfinite(volume)) or np.any(volume<0):
            raise ValueError(f'{column}: exports must be finite and nonnegative')
        errors[package]=float(np.max(np.abs(volume+budget[package].to_numpy()*budget.dt_days.to_numpy())))
    routed=d.get('routed_runoff_m3',d.OUT_RUNOFF_m3)
    reinfiltration=d.get('runoff_reinfiltration_m3',0.)
    if np.any(np.asarray(routed)<-1e-8) or np.any(np.asarray(reinfiltration)<-1e-8):
        raise ValueError('Runoff delivery volumes must be nonnegative')
    errors['runoff_partition']=float(np.max(np.abs(d.OUT_RUNOFF_m3-routed-reinfiltration)))
    api_expected=d.OUT_GW_EXCHANGE_m3+reinfiltration
    errors['API']=float(np.max(np.abs(budget.API.to_numpy()*budget.dt_days.to_numpy()-api_expected.to_numpy())))
    expected=routed+d.channel_drain_m3+d.surface_seepage_m3
    errors['outlet']=float(np.max(np.abs(d.outlet_m3-expected)))
    return errors


def coupled_residual(d,budget):
    surface=d.soil_storage_m3+d.OUT_SWE_m3+d.OUT_WDEW_m3+d.OUT_SNOW_CANOPY_m3
    delta_gw=-(budget['STO-SS']+budget['STO-SY']).to_numpy()*budget.dt_days.to_numpy()
    return d.OUT_PREC_m3-d.OUT_EVAP_m3-d.outlet_m3-d.get('deep_export_m3',0.)-surface.diff()-delta_gw


def annual_water_balance(d,budget):
    """Sum UTC windows by their start year; do not extrapolate incomplete years."""
    fluxes=['OUT_PREC_m3','OUT_EVAP_m3','OUT_RUNOFF_m3','channel_drain_m3',
            'surface_seepage_m3','deep_export_m3','outlet_m3','OUT_GW_EXCHANGE_m3',
            'routed_runoff_m3','runoff_reinfiltration_m3','api_exchange_m3']
    table=d.reindex(columns=fluxes,fill_value=0.).copy()
    table['groundwater_storage_change_m3']=-(budget['STO-SS']+budget['STO-SY']).to_numpy()*budget.dt_days.to_numpy()
    surface=d.soil_storage_m3+d.OUT_SWE_m3+d.OUT_WDEW_m3+d.OUT_SNOW_CANOPY_m3
    table['surface_storage_change_m3']=surface.diff()
    table['coupled_residual_m3']=coupled_residual(d,budget)
    table['simulated_days']=budget.dt_days.to_numpy()
    table['budget_windows']=table.coupled_residual_m3.notna().astype(int)
    # Timestamps are window endpoints: midnight on Jan 1 belongs to Dec 31.
    years=(pd.to_datetime(d.date)-pd.Timedelta(nanoseconds=1)).dt.year
    return table.groupby(years.to_numpy()).sum(min_count=1).rename_axis('year_UTC')


def daily_windows(d,hours):
    """Sum fluxes and average inventories on fixed EST days."""
    hourly=d.loc[d.index.repeat(hours)].copy()
    hourly.index=pd.DatetimeIndex([t-pd.Timedelta(hours=hours-i+5) for t in d.index for i in range(hours)])
    states=[c for c in d if c.endswith('_storage_m3') or c in ('OUT_SWE_m3','OUT_WDEW_m3','OUT_SNOW_CANOPY_m3')]
    volumes=[c for c in d if c.endswith('_m3') and c not in states]
    hourly[volumes]=hourly[volumes]/hours
    daily=hourly.select_dtypes('number').resample('D').sum()
    full_day=hourly.resample('D').size().eq(24)
    for key in states+['dry_upper_cells','dry_columns','confined_uppermost_wet_cells']:
        if key in hourly:daily[key]=hourly[key].resample('D').mean().where(full_day)
    daily['q_m3_s']=(daily.outlet_m3/86400).where(full_day)
    return hourly,daily,full_day


def analyze(name,complete=True):
    run=ROOT/'runs'/name;output=ROOT/'analysis'/name;output.mkdir(exist_ok=True)
    d=pd.read_csv(run/'timeseries.csv');g=np.load(run/'geometry.npz')
    if 'deep_export_m3' not in d:d['deep_export_m3']=0.
    h=np.load(run/'heads.npy',mmap_mode='r')[:len(d)] if (run/'heads.npy').exists() else np.load(run/'heads.npz')['heads']
    layer_heads,pressure_proxy=load_layer_outputs(run,g,len(d))
    if layer_heads is not None:
        np.testing.assert_allclose(h,layer_heads[:,0,:],rtol=0,atol=1e-10)
        h=pressure_proxy
    d.index=pd.to_datetime(d.date)
    hours=int(json.loads((run/'status.json').read_text())['coupling_hours'])
    # Published PIHM forcing uses UTC; observed metadata specify fixed EST.
    # Split window volumes uniformly into hours before assigning local days,
    # so windows straddling midnight retain exactly the same total volume.
    hourly,daily,full_day=daily_windows(d,hours)
    obs=pd.read_csv(ROOT/'data/processed/approved_daily_observations.csv',index_col=0,parse_dates=True).reindex(daily.index)
    if 'tri' in g.files and 'nodes' in g.files:
        mesh=gpd.GeoDataFrame(geometry=[Polygon(g['nodes'][tri,1:3]) for tri in g['tri']],crs=26718)
    else:
        mesh=gpd.read_file(ROOT/'data/processed/published_mesh.geojson')
    wells=pd.read_csv(ROOT/'data/processed/well_metadata.csv')
    assumptions=json.loads((run/'model_assumptions.json').read_text())
    reference=assumptions.get('observation_reference','legacy')
    support=None
    if reference=='noaa_point_v1':
        from well_reference import well_observation_support
        support=well_observation_support(g).set_index('well')
    elif reference!='legacy':
        raise ValueError(f'Unknown well observation reference: {reference}')
    transform=Transformer.from_crs(4326,26718,always_xy=True)
    mappings=[];layer_support=[]
    for w in wells.itertuples():
        if support is None:
            point=Point(*transform.transform(w.longitude,w.latitude));cells=np.flatnonzero(mesh.covers(point))
            if len(cells)!=1:raise ValueError(f'{w.well} is not in exactly one model cell')
            cell=int(cells[0]);surface=float(g['top'][cell])
        else:
            cell=int(support.loc[w.well,'head_index_0based'])
            surface=float(support.loc[w.well,'point_surface_m'])
        mappings.append({'well':w.well,'cell':cell+1,'model_surface_m':float(g['top'][cell]),
                         'depth_reference_m':surface,'survey_well_top_m':w.well_top_elevation_m,'reference':reference})
        if layer_heads is None:
            daily[w.well+'_depth_m']=pd.Series(np.repeat(surface-h[:,cell],hours),index=hourly.index).resample('D').mean().where(full_day)
            daily[w.well+'_well_reference_depth_m']=pd.Series(np.repeat(w.well_top_elevation_m-h[:,cell],hours),index=hourly.index).resample('D').mean().where(full_day)
        else:
            from groundwater_layers import completion_layer_candidates
            diagnostic=layer_well_diagnostics(layer_heads[:,:,cell],g['gw_layer_tops'][:,cell],g['gw_botm'][:,cell],h[:,cell])
            daily[w.well+'_depth_m']=complete_daily_state(surface-h[:,cell],hours,hourly.index)
            daily[w.well+'_well_reference_depth_m']=complete_daily_state(w.well_top_elevation_m-h[:,cell],hours,hourly.index)
            daily[w.well+'_uppermost_wet_pressure_depth_m']=daily[w.well+'_depth_m']
            daily[w.well+'_resolved_water_table_depth_m']=complete_daily_state(surface-diagnostic['resolved_water_table'],hours,hourly.index)
            for layer,label in enumerate(('upper','lower')):
                head=layer_heads[:,layer,cell]
                daily[f'{w.well}_{label}_layer_head_m']=complete_daily_state(head,hours,hourly.index)
                daily[f'{w.well}_{label}_layer_depth_m']=complete_daily_state(surface-head,hours,hourly.index)
                daily[f'{w.well}_{label}_layer_well_reference_depth_m']=complete_daily_state(w.well_top_elevation_m-head,hours,hourly.index)
            for key in ('upper_dry','column_dry','confined'):
                daily[f'{w.well}_{key}_fraction']=complete_daily_state(diagnostic[key].astype(float),hours,hourly.index)
            layer_support.append(dict(well=w.well,cell_1based=cell+1,
                point_terrain_completion=completion_layer_candidates(surface,w.reported_well_depth_m,g['gw_layer_tops'],g['gw_botm'],cell),
                reported_top_completion=completion_layer_candidates(w.well_top_elevation_m,w.reported_well_depth_m,g['gw_layer_tops'],g['gw_botm'],cell),
                upper_layer_dry_fraction=float(diagnostic['upper_dry'].mean()),
                column_dry_fraction=float(diagnostic['column_dry'].mean()),
                uppermost_wet_confined_fraction=float(diagnostic['confined'].mean()),
                note='Completion candidates are geometric overlap only. Screen intervals and measured contributing layer are unknown; no layer is chosen by fit.'))
    daily.to_csv(output/'simulated_daily.csv',index_label='date_EST')
    pd.DataFrame(mappings).to_csv(output/'well_mapping.csv',index=False)
    result={'run':name,'complete':complete,'days':float(d.elapsed_days.max()),'complete_local_days':int(full_day.sum()),'clock_note':'PIHM UTC clock supported by Shi 2012 thesis and source shortwave climatology (17 UTC solar peak). Converted to fixed EST for observed daily comparisons. Window volumes uniformly apportioned across hours; partial days excluded.',
            'groundwater_note':'Grid-surface depth comparison is provisional. Centered RMSE tests variation without claiming verified absolute head. Survey-reference depths also saved.',
            'periods':{},'timing':{'vic_seconds':float(d.vic_seconds.sum()),'mf6_seconds':float(d.mf6_seconds.sum())},
            'numerics':{'max_api_error_m3_day':float(d.api_error_m3_day.max()),'max_vic_error_mm':float(d.max_vic_water_error_mm.max())}}
    result['observation_reference']=reference
    if support is not None:
        result['groundwater_note']='NOAA-grid well positions and fixed original source-plane terrain reference, identical across mesh refinements. Reported well-top reference also retained. Casing height and vertical datum remain uncertain; centered fluctuation errors avoid fitting those static offsets.'
        support.to_csv(output/'well_observation_support.csv')
    if layer_heads is not None:
        result['groundwater_note']+=' Primary depths use the uppermost wet-layer pressure-head proxy; confined pressure heads are not a resolved free water table. Upper and lower layer depths are retained separately. Missing dry-column proxy values remain missing; daily proxy averages require all24hours. Unknown screens prevent assigning an observed well to the best-fitting layer.'
        result['groundwater_primary_quantity']='uppermost_wet_layer_pressure_head_proxy'
        result['layer_observation_support']=layer_support
        result['layer_metrics_note']='Per-layer metrics are diagnostics, not observed-layer assignments or independent calibration targets. The 2011 evaluation has already been viewed; later structural changes are development, not untouched validation.'
        (output/'completion_layer_candidates.json').write_text(json.dumps(layer_support,indent=2)+'\n')
    for label,first,last in [('calibration','2009-01-01','2010-12-31'),('validation','2011-01-01','2011-12-31')]:
        s=daily.loc[first:last];o=obs.reindex(s.index)
        period={'streamflow':metrics(o.discharge_m3_day/86400,s.q_m3_s)}
        for w in wells.well:
            period[w]=metrics(o[w+'_reported_depth_m'],s[w+'_depth_m'])
            if layer_heads is not None:
                for layer in ('upper','lower'):
                    period[w+'_'+layer+'_layer']=metrics(o[w+'_reported_depth_m'],s[w+'_'+layer+'_layer_depth_m'])
                    period[w+'_'+layer+'_layer_reported_top']=metrics(o[w+'_reported_depth_m'],s[w+'_'+layer+'_layer_well_reference_depth_m'])
        result['periods'][label]=period
    if complete:
        cbc=flopy.utils.CellBudgetFile(run/'mf6/flow.cbc',precision='double')
        try:budget=native_budget(cbc)
        finally:cbc.close()
        budget.to_csv(output/'mf6_budget.csv',index=False)
        drain_errors=drainage_volume_errors(d,budget)
        result['numerics']['max_drainage_volume_difference_m3']=drain_errors
        result['numerics']['max_mf6_domain_residual_m3']=float(budget.residual_m3.abs().max())
        result['numerics']['cumulative_mf6_residual_m3']=float(budget.residual_m3.sum())
        result['numerics']['cumulative_api_volume_difference_m3']=float((budget.API*budget.dt_days).sum()-(d.OUT_GW_EXCHANGE_m3+d.get('runoff_reinfiltration_m3',0.)).sum())
        # Exclude first window: its initial canopy/snow inventories were not
        # separately recorded. All subsequent storage differences are exact
        # differences of saved states, not differences of averaged storages.
        residual=coupled_residual(d,budget)
        pd.DataFrame({'date':d.date,'residual_m3':residual}).to_csv(output/'coupled_budget.csv',index=False)
        result['numerics']['max_coupled_residual_m3_excluding_initial_window']=float(residual.iloc[1:].abs().max())
        result['numerics']['cumulative_coupled_residual_m3_excluding_initial_window']=float(residual.iloc[1:].sum())
        result['numerics']['accepted']=bool(result['numerics']['max_mf6_domain_residual_m3']<.01 and result['numerics']['max_api_error_m3_day']<1e-6 and result['numerics']['max_coupled_residual_m3_excluding_initial_window']<.01 and max(drain_errors.values())<.01)
        annual=annual_water_balance(d,budget)
        annual.to_csv(output/'annual_water_balance.csv')
        result['deep_export']={'volume_m3':float(d.deep_export_m3.sum()),'included_in_gauged_streamflow':False,
            'note':'Optional DEEP_EXIT is head-dependent export across the lower groundwater boundary. It is counted once in total native DRN and coupled mass balance, separately from channel flow. Its resistance length is an assumed boundary sensitivity, not a measured aquifer depth.'}
        result['annual_water_balance_note']='UTC window totals by start year; simulated_days identifies partial years. Native STO gives groundwater storage change. Surface-storage and coupled-residual totals omit the first window because initial VIC inventories were not recorded; budget_windows reports the retained count. No annual extrapolation.'
    temporary=output/f'assessment.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temporary.replace(output/'assessment.json')
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(4,1,figsize=(11,9),sharex=True,layout='constrained')
    axes[0].plot(daily.index,daily.q_m3_s,label='VIC–MF6',color='#2166ac',lw=.8)
    axes[0].plot(obs.index,obs.discharge_m3_day/86400,label='Observed',color='#303030',lw=.8)
    axes[0].set_title('Shale Hills: simulated and observed hydrology');axes[0].set_ylabel('Discharge (m³/s)');axes[0].legend(frameon=False,ncol=2)
    for ax,w in zip(axes[1:],wells.well):
        ax.plot(daily.index,daily[w+'_depth_m'],color='#2166ac',lw=.8,label='Uppermost wet pressure proxy')
        ax.plot(obs.index,obs[w+'_reported_depth_m'],color='#303030',lw=.8,label='Observed')
        if layer_heads is not None:
            ax.plot(daily.index,daily[w+'_upper_layer_depth_m'],color='#7c9b7b',ls='--',lw=.65,label='Upper layer pressure head')
            ax.plot(daily.index,daily[w+'_lower_layer_depth_m'],color='#b2673b',ls=':',lw=.8,label='Lower layer pressure head')
        ax.set_ylabel(f'{w} '+('proxy depth (m)' if layer_heads is not None else 'depth (m)'));ax.invert_yaxis()
    if layer_heads is not None:axes[1].legend(frameon=False,ncol=2,fontsize=7)
    for ax in axes:ax.grid(alpha=.15)
    fig.supxlabel('Depth reference: '+('fixed source-point terrain' if support is not None else 'model cell surface')+'; reported observation reference remains provisional.'+(' Layer curves are pressure heads; screens unknown.' if layer_heads is not None else ''),fontsize=8)
    fig.savefig(output/'observed_comparison.png',dpi=170);fig.savefig(output/'observed_comparison.pdf');plt.close(fig)
    maps=mesh.to_crs(4326);maps['first']=g['top']-h[0];maps['last']=g['top']-h[-1];maps['change']=h[0]-h[-1]
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    finite_depth=np.r_[maps['first'],maps['last']];finite_depth=finite_depth[np.isfinite(finite_depth)]
    vmin=float(finite_depth.min()) if len(finite_depth) else 0.
    vmax=float(finite_depth.max()) if len(finite_depth) else 1.
    finite_change=maps.change[np.isfinite(maps.change)]
    lim=max(float(finite_change.abs().max()),.01) if len(finite_change) else .01
    titles=['Initial pressure-proxy depth','Final pressure-proxy depth','Pressure-proxy depth change'] if layer_heads is not None else ['Initial simulated depth','Final simulated depth','Change in depth']
    for ax,column,title in zip(axes,['first','last','change'],titles):
        if np.isfinite(maps[column]).any():
            maps.plot(column=column,ax=ax,cmap='RdBu_r',legend=True,vmin=-lim if column=='change' else vmin,vmax=lim if column=='change' else vmax,legend_kwds={'label':'m','shrink':.55})
        else:
            maps.boundary.plot(ax=ax,color='.7',lw=.3)
            ax.text(.5,.5,'No wet-layer pressure-head value',transform=ax.transAxes,ha='center',fontsize=8)
        ax.set_title(title);ax.set_axis_off()
    fig.savefig(output/'groundwater_maps.png',dpi=180);fig.savefig(output/'groundwater_maps.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    labels={'OUT_PREC_m3':'Precip.','OUT_EVAP_m3':'ET','OUT_RUNOFF_m3':'Runoff','channel_drain_m3':'Channel','surface_seepage_m3':'Seepage'}
    if d.deep_export_m3.any():labels['deep_export_m3']='Deep export'
    components=[c for c in labels if c in d]
    axes[0].bar(range(len(components)),[d[c].sum()/g['area'].sum()*1000 for c in components],width=.45,color=['#2166ac','#bd6b45','#5a95b5','#63846b','#9d85ad','#766454'][:len(components)])
    axes[0].set_xticks(range(len(components)),[labels[c] for c in components],rotation=20)
    axes[0].set_ylabel('Cumulative depth (mm)');axes[0].set_title('Water-balance components')
    axes[1].bar(['VIC','MF6'],[d.vic_seconds.sum(),d.mf6_seconds.sum()],width=.35,color=['#527eaa','#7c9b7b'])
    axes[1].set_ylabel('Seconds');axes[1].set_title('Component execution time')
    fig.savefig(output/'balance_and_timing.png',dpi=170);fig.savefig(output/'balance_and_timing.pdf');plt.close(fig)
    (output/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>{name}</title><style>body{{max-width:1200px;margin:auto;font:17px Georgia}}img{{width:100%}}</style><a href="../index.html">Study dashboard</a><h1>{name}</h1><p>Application trial. See assessment metrics and study dashboard for calibration status. Completed execution alone does not establish validation; short pilots include initial adjustment.</p><a href="assessment.json">Metrics and numerical budgets</a><img src="observed_comparison.png"><img src="groundwater_maps.png"><img src="balance_and_timing.png">')
    return result


def dashboard():
    from gallery import render
    render()


def timing_report():
    """Separate measured component calls from otherwise unprofiled wall time."""
    rows=[]
    for path in sorted((ROOT/'runs').glob('*supply-v1*/status.json')):
        status=json.loads(path.read_text())
        if status['status']!='completed':continue
        data=pd.read_csv(path.parent/'timeseries.csv')
        vic=float(data.vic_seconds.sum());mf6=float(data.mf6_seconds.sum())
        wall=status['seconds'];days=status['days']
        rows.append(dict(run=status['name'],days=days,wall_seconds=wall,
            seconds_per_day=wall/days,minutes_per_year=wall/days*365/60,
            vic_seconds=vic,mf6_seconds=mf6,other_seconds=wall-vic-mf6))
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'analysis/timing_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    bottom=np.zeros(len(frame))
    for key,label,color in [('vic_seconds','VIC window preparation and execution','#527eaa'),
                            ('mf6_seconds','MF6 advance','#63846b'),
                            ('other_seconds','Other wall time (not yet subdivided)','#b4b4b4')]:
        values=frame[key]/frame.days*365/60
        ax.bar(np.arange(len(frame)),values,bottom=bottom,width=.45,label=label,color=color)
        bottom+=values
    labels=[n.replace('baseline-supply-v1-2008-2011-6h','Baseline').replace('screen-supply-v1-','').replace('-6h','').replace('_scale','').replace('_',' ') for n in frame.run]
    ax.set_xticks(np.arange(len(frame)),labels,rotation=25,ha='right')
    ax.set(ylabel='Wall minutes per simulated year',title='Shale Hills run time')
    ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(ROOT/'analysis/timing_summary.png',dpi=170)
    fig.savefig(ROOT/'analysis/timing_summary.pdf');plt.close(fig)
