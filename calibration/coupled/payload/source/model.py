"""Small native VIC–MF6 application; published geometry, explicit pilot assumptions."""
from pathlib import Path
import io
import json
import os
import sys
import time
import logging
import subprocess
import hashlib
import shutil
import tempfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import netCDF4 as nc
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.cache/matplotlib'))
import flopy
from pyproj import Transformer
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
BUNDLE = PROJECT/'vic-mf6-bundle'
NATIVE = BUNDLE/'.native/install'
VIC_EXE = ROOT/'code/vic-supply/vic/drivers/image/vic_image.exe'
SOURCE = ROOT/'data/published_model_inputs/input/Complex'
FIELDS = ['OUT_PREC','OUT_EVAP','OUT_RUNOFF','OUT_BASEFLOW','OUT_GW_EXCHANGE',
          'OUT_WATER_ERROR','OUT_SOIL_MOIST','OUT_SWE','OUT_WDEW','OUT_SNOW_CANOPY']
ET_COMPONENTS = ['OUT_TRANSP_VEG','OUT_EVAP_BARE','OUT_EVAP_CANOP','OUT_SUB_SNOW','OUT_SUB_CANOP']


def output_fields(parameters):
    # Additional fields are water depths (mm); SUB_SNOW already includes blowing sublimation.
    return FIELDS + (ET_COMPONENTS + ['OUT_RAINF','OUT_SNOWF','OUT_SNOW_MELT']
                     if parameters.get('process_diagnostics',False) else [])


def geometry():
    lines=(SOURCE/'Complex.mesh').read_text().splitlines()
    n=int(lines[0].split()[1])
    tri=np.loadtxt(io.StringIO('\n'.join(lines[2:2+n])),dtype=int)[:,1:4]-1
    nodes=np.loadtxt(io.StringIO('\n'.join(lines[n+4:])))
    xy=nodes[tri,1:3]
    signed=(xy[:,1,0]-xy[:,0,0])*(xy[:,2,1]-xy[:,0,1])-(xy[:,2,0]-xy[:,0,0])*(xy[:,1,1]-xy[:,0,1])
    # MF6 DISV requires clockwise vertices.
    tri[signed>0]=tri[signed>0,::-1]
    centers=xy.mean(axis=1)
    lon,lat=Transformer.from_crs(26718,4326,always_xy=True).transform(*centers.T)
    att=pd.read_csv(SOURCE/'Complex.att',sep=r'\s+')
    soils=pd.read_csv(SOURCE/'Complex.soil',sep=r'\s+',skiprows=1,nrows=5).set_index('INDEX').loc[att.SOIL].reset_index()
    return dict(n=n,tri=tri,nodes=nodes,centers=centers,lon=lon,lat=lat,area=np.abs(signed)/2,
                top=nodes[tri,4].mean(axis=1),bottom=nodes[tri,3].mean(axis=1),soils=soils,att=att)


def soil_stress_thresholds(soil, mode='legacy'):
    """Dimensionless VIC thresholds; retention-derived values are test priors."""
    if mode == 'legacy':
        return np.full(len(soil), .75), np.full(len(soil), .30)
    if mode != 'retention':
        raise ValueError(f'Unknown soil stress mode: {mode}')
    def saturation(pressure_pa):
        head = pressure_pa / 9806.65
        theta = soil.MINSMC + (soil.MAXSMC-soil.MINSMC)*(1+(soil.ALPHA*head)**soil.BETA)**(-(1-1/soil.BETA))
        return np.asarray(theta/soil.MAXSMC)
    critical, wilting = .7*saturation(33000.), saturation(1500000.)
    if not np.all(np.isfinite(critical) & np.isfinite(wilting) & (wilting > 0) & (critical > wilting) & (critical < 1)):
        raise ValueError('Retention-derived stress thresholds must satisfy 0 < wilting < critical < 1')
    return critical, wilting


def effective_channel_conductance(bed, conductivity, thickness, length, distance, mode='bed_only'):
    """Series bank and bed resistance, with rectangular full-thickness bank flow."""
    if mode == 'bed_only':
        return bed
    if mode != 'bank_series':
        raise ValueError(f'Unknown channel resistance mode: {mode}')
    values = np.asarray([bed, conductivity, thickness, length, distance])
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError('Bank and bed conductance require finite positive geometry and conductivity')
    bank = conductivity*thickness*length/distance
    return 1/(1/bed+1/bank)


def groundwater_conductivity_scales(parameters):
    """Independent regolith Kv only when requested; preserve legacy Kh/Kv tie."""
    horizontal=parameters['gw_k_scale']
    vertical=parameters.get('gw_kv_scale',horizontal)
    if not np.all(np.isfinite([horizontal,vertical])) or min(horizontal,vertical)<=0:
        raise ValueError('Groundwater conductivity scales must be finite and positive')
    return horizontal,vertical


def annual_source_lai(path=SOURCE/'Complex.lai', years=range(2008, 2012)):
    """Daily interpolation of the prescribed MODIS series, then calendar-month means."""
    source = pd.read_csv(path, sep=r'\s+', skiprows=3, names=['date', 'clock', 'lai'])
    dates = pd.DatetimeIndex(pd.to_datetime(source.date+' '+source.clock))
    values = source.lai.to_numpy(float)
    if not dates.is_monotonic_increasing or dates.has_duplicates or not np.all(np.isfinite(values) & (values >= 0)):
        raise ValueError('LAI source must contain ordered unique dates and finite nonnegative values')
    days = pd.date_range(f'{min(years)}-01-01 12:00', f'{max(years)}-12-31 12:00', freq='D')
    if days[0] < dates[0] or days[-1] > dates[-1]:
        raise ValueError('Annual LAI requires bracketing source records; extrapolation is prohibited')
    seconds = dates.to_numpy(dtype='datetime64[s]').astype('int64')
    target = days.to_numpy(dtype='datetime64[s]').astype('int64')
    upper = np.searchsorted(seconds, target, side='left').clip(1, len(seconds)-1)
    daily = pd.DataFrame({'lai':np.interp(target, seconds, values),
                          'source_gap_days':(seconds[upper]-seconds[upper-1])/86400}, index=days)
    daily.index.name = 'date'
    monthly = daily.groupby([days.year, days.month]).agg(lai=('lai','mean'), max_source_gap_days=('source_gap_days','max'))
    monthly.index.names = ['year', 'month']
    counts = source.assign(year=dates.year, month=dates.month).groupby(['year','month']).size()
    monthly['source_records'] = counts.reindex(monthly.index, fill_value=0)
    if len(monthly) != 12*len(years):
        raise ValueError('Annual LAI must cover every requested month')
    return monthly, daily


def parameter_file(params, start, parameters):
    mode = parameters.get('lai_mode', 'repeat_2008')
    if mode == 'repeat_2008':
        return params
    if mode not in ('annual_source','field_2010'):
        raise ValueError(f'Unknown LAI mode: {mode}')
    return params.with_name(f'parameters.{start.year}.nc')


def vic_inputs(work,g,parameters):
    """Write independent land columns with the same areas as MF6 triangles."""
    n=g['n']; domain=work/'domain.nc'; params=work/'parameters.nc'
    with nc.Dataset(domain,'w') as d:
        d.createDimension('y',1);d.createDimension('x',n)
        for name,values in [('lat',g['lat']),('lon',g['lon']),('mask',np.ones(n)),('area',g['area']),('frac',np.ones(n))]:
            v=d.createVariable(name,'i4' if name=='mask' else 'f8',('y','x'));v[:]=values[None,:]
    template=BUNDLE/'examples/stehekin/input/stehekin_parameters_20160327.nc'
    with nc.Dataset(template) as src,nc.Dataset(params,'w') as d:
        for name,dim in src.dimensions.items():d.createDimension(name,1 if name in ('lat','snow_band') else n if name=='lon' else len(dim))
        # Template supplies format and standard vegetation library entries only.
        for name,v in src.variables.items():
            kw={'fill_value':v._FillValue} if '_FillValue' in v.ncattrs() else {}
            out=d.createVariable(name,v.datatype,v.dimensions,**kw)
            out.setncatts({a:v.getncattr(a) for a in v.ncattrs() if a!='_FillValue'})
            a=v[:]
            for axis,dim in enumerate(v.dimensions):
                if dim in ('lat','lon','snow_band'):a=np.take(a,[0],axis=axis)
            out[:]=np.broadcast_to(a,out.shape)
        # Parameters and domain must have identical grid dimension names.
        d.renameDimension('lat','y');d.renameDimension('lon','x')
        d['lat'][:]=g['lat'].mean();d['lon'][:]=g['lon']
        depth=np.array([.05,.10,.15])*parameters['soil_depth_scale']
        soil=g['soils']; porosity=soil.MAXSMC.to_numpy()
        critical, wilting = soil_stress_thresholds(soil, parameters.get('soil_stress_mode', 'legacy'))
        pd.DataFrame({'cell':np.arange(1,n+1),'soil_class':g['att'].SOIL,
                      'Wcr_FRACT':critical,'Wpwp_FRACT':wilting}).to_csv(work/'soil_stress_thresholds.csv',index=False)
        bubble=[];expt=[]
        for row in soil.itertuples():
            suction=np.geomspace(.3,150,40)
            theta=row.MINSMC+(row.MAXSMC-row.MINSMC)*(1+(row.ALPHA*suction)**row.BETA)**(-(1-1/row.BETA))
            s=theta/row.MAXSMC
            fit=least_squares(lambda p: np.log(np.exp(p[0])*s**(-p[1]))-np.log(suction),[-2,4],bounds=([-10,.1],[4,20]))
            bubble.append(np.exp(fit.x[0])*100);expt.append(3+2*fit.x[1])
        scalar={'mask':1,'run_cell':1,'gridcell':np.arange(1,n+1),'cellnum':np.arange(1,n+1),
                'lats':g['lat'],'lons':g['lon'],'elev':g['top'],'infilt':parameters['infilt'],
                'Ds':.1,'Dsmax':10.,'Ws':.8,'c':2.,'avg_T':9.,'dp':4.,'off_gmt':0.,
                'rough':.01,'snow_rough':.001,'annual_prec':1000.,'fs_active':0,'Nveg':1}
        for name,value in scalar.items():d[name][:]=np.asarray(value)
        layers={'expt':expt,'Ksat':soil.KSATV.to_numpy()*86400000*parameters['soil_k_scale'],
                'phi_s':-.1,'bubble':bubble,'quartz':soil.QTZ.to_numpy(),
                'bulk_density':2650*(1-porosity),'soil_density':2650.,
                'Wcr_FRACT':critical,'Wpwp_FRACT':wilting,'resid_moist':soil.MINSMC.to_numpy()}
        for name,value in layers.items():d[name][:]=np.broadcast_to(value,(3,1,n))
        d['depth'][:]=np.broadcast_to(depth[:,None,None],(3,1,n))
        d['init_moist'][:]=depth[:,None,None]*1000*porosity[None,None,:]*.65
        d['AreaFract'][:]=1.;d['elevation'][:]=g['top'];d['Pfactor'][:]=1.
        d['Cv'][:]=0.
        for i,lc in enumerate(g['att'].LC):d['Cv'][int(lc)-1,0,i]=1.
        lai=pd.read_csv(SOURCE/'Complex.lai',sep=r'\s+',skiprows=3,names=['date','clock','lai'])
        lai.index=pd.to_datetime(lai.date+' '+lai.clock)
        monthly=lai.loc['2008'].lai.groupby(lai.loc['2008'].index.month).mean().reindex(range(1,13)).interpolate(limit_direction='both')
        d['LAI'][:]=np.broadcast_to(monthly.to_numpy()[None,:,None,None],(12,12,1,n))
        d['root_depth'][:]=np.broadcast_to(depth[None,:,None,None],(12,3,1,n))
        d['root_fract'][:]=np.broadcast_to(np.array([.3,.4,.3])[None,:,None,None],(12,3,1,n))
        for name,value in {'overstory':1,'rarc':100.,'wind_h':10.,'RGL':30.,'rad_atten':.5,'wind_atten':.5,'trunk_ratio':.2}.items():d[name][:]=value
        for i in range(12):d['rmin'][i]=([125,150,150,100,125]+[150]*7)[i]*parameters['rmin_scale']
        d['albedo'][:]=.17;d['veg_rough'][:]=.5;d['displacement'][:]=6.
        d.description=f'Shale Hills pilot; {depth.sum():.3f} m effective active soil, disjoint from MF6. See model_assumptions.json.'
    if parameters.get('lai_mode', 'repeat_2008') in ('annual_source','field_2010'):
        monthly, daily = annual_source_lai()
        monthly.to_csv(work/'lai_monthly_source.csv')
        daily.to_csv(work/'lai_daily_interpolation.csv')
        for year in range(2008, 2012):
            target = params.with_name(f'parameters.{year}.nc')
            shutil.copy2(params, target)
            with nc.Dataset(target, 'r+') as d:
                d['LAI'][:] = monthly.loc[year, 'lai'].to_numpy()[None,:,None,None]
                d.lai_source = f'Complex.lai prescribed MODIS series, {year}; daily linear interpolation then monthly means; see lai_daily_interpolation.csv for gaps. Same basin series for all vegetation classes.'
        if parameters['lai_mode']=='field_2010':
            values={int(k):float(v) for k,v in parameters['field_lai_2010'].items()}
            if set(values)!=set(range(5,11)) or not all(np.isfinite(v) and v>=0 for v in values.values()):
                raise ValueError('Field LAI requires finite nonnegative monthly means for May–October 2010 only')
            records=[]
            with nc.Dataset(params.with_name('parameters.2010.nc'),'r+') as d:
                for month,value in sorted(values.items()):
                    records.append(dict(month=month,source_lai=float(monthly.loc[(2010,month),'lai']),field_lai=value))
                    d['LAI'][:,month-1,:,:]=value
                d.lai_source='May–October 2010: fixed 51-site CZO field panel, daily interpolation then monthly mean. Other months retain source annual LAI. See field_lai_provenance in model_assumptions.json.'
            pd.DataFrame(records).to_csv(work/'lai_monthly_field_override.csv',index=False)
    elif parameters.get('lai_mode', 'repeat_2008') != 'repeat_2008':
        raise ValueError('Unknown LAI mode')
    # Version alternate forcing caches by content, so a case cannot reuse old weather.
    grid_tag = hashlib.sha256(g['tri'].tobytes()+g['nodes'].tobytes()).hexdigest()[:12]
    source_dir=Path(parameters.get('forcing_directory', ROOT/'data/processed'))
    source_paths=[source_dir/f'forcing.{year}.nc' for year in range(2008,2012)]
    if not all(p.is_file() for p in source_paths):
        raise ValueError('Complete 2008–2011 forcing files are required')
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    cache_name='forcing-'+grid_tag if parameters.get('channel_refinement', 0) else 'forcing'
    if 'forcing_directory' in parameters:
        cache_name+='-'+hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()[:12]
    forcing=ROOT/'models'/cache_name
    forcing.mkdir(parents=True,exist_ok=True)
    (work/'forcing_source.json').write_text(json.dumps({'directory':str(source_dir),'sha256':source_hashes},indent=2)+'\n')
    for year in range(2008,2012):
        target=forcing/f'forcing.{year}.nc'
        if target.exists():continue
        with nc.Dataset(source_dir/f'forcing.{year}.nc') as src,nc.Dataset(target,'w') as d:
            d.createDimension('time',len(src.dimensions['time']));d.createDimension('y',1);d.createDimension('x',n)
            for name in ('time',):
                v=src[name];out=d.createVariable(name,'f8',('time',));out.setncatts({a:v.getncattr(a) for a in v.ncattrs() if a!='_FillValue'});out[:]=v[:]
            for name in ('lat','lon'):
                v=d.createVariable(name,'f8',('y','x'));v[:]=g[name][None,:]
            for name in ('prcp','tas','pres','dswrf','dlwrf','vp','wind'):
                v=d.createVariable(name,'f8',('time','y','x'),zlib=True,complevel=1,chunksizes=(24,1,n));v.units=src[name].units
                for first in range(0,len(d.dimensions['time']),744):v[first:first+744]=np.broadcast_to(src[name][first:first+744],(len(src[name][first:first+744]),1,n))
    return domain,params,forcing/'forcing.'


DEFAULTS=dict(soil_depth_scale=1.,soil_k_scale=1.,gw_k_scale=1.,sy=.15,infilt=.15,rmin_scale=1.,exchange_scale=.01,drain_scale=1.)


def mf6_damping_options(parameters):
    """One optional fixed-damping check; leave COMPLEX defaults unchanged otherwise."""
    mode=parameters.get('mf6_damping','default')
    if mode == 'default':
        return {}
    if mode == 'simple':
        return dict(under_relaxation='SIMPLE',under_relaxation_gamma=.2)
    raise ValueError('mf6_damping must be default or simple')


def deep_exit_records(layers, area, resistance_length_m):
    """Conceptual outward basal leakage; native DRN closes when head reaches base."""
    if layers is None:
        raise ValueError('Deep export requires the explicit bedrock layer')
    if not np.isfinite(resistance_length_m) or resistance_length_m <= 0:
        raise ValueError('Deep resistance length must be finite and positive')
    area=np.asarray(area)
    bottom=np.asarray(layers['botm'][1])
    kv=np.asarray(layers['k33'][1])
    if area.shape != bottom.shape or kv.shape != bottom.shape or not np.all(np.isfinite([area,bottom,kv])) or np.any(area <= 0) or np.any(kv <= 0):
        raise ValueError('Invalid deep boundary geometry or conductivity')
    return [((1,i),float(bottom[i]),float(kv[i]*area[i]/resistance_length_m)) for i in range(len(area))]


def build(work,start,days,hours,parameters,initial_head=None):
    kh_scale,kv_scale=groundwater_conductivity_scales(parameters)
    damping=mf6_damping_options(parameters)
    xt3d=parameters.get('mf6_xt3d',False)
    if not isinstance(xt3d,bool):
        raise ValueError('mf6_xt3d must be an explicit boolean')
    work.mkdir(parents=True,exist_ok=False)
    g=geometry()
    riv=pd.read_csv(SOURCE/'Complex.riv',sep=r'\s+',skiprows=1,nrows=20)
    refinement=parameters.get('channel_refinement',0)
    if refinement:
        if refinement != 2:
            raise ValueError('Channel refinement test requires exactly two local subdivision levels')
        from mesh_refinement import refine_geometry
        g,riv=refine_geometry(g,riv,reach_ids=(9,10,11),levels=refinement)
        riv.to_csv(work/'refined_river.csv',index=False)
    domain,params,forcing=vic_inputs(work,g,parameters)
    interface=g['top']-.3*parameters['soil_depth_scale']
    g['interface']=interface
    assert np.all(interface>g['bottom'])
    bedrock=parameters.get('bedrock_thickness_m',0.)
    if not np.isfinite(bedrock) or bedrock < 0:
        raise ValueError('Bedrock extension must be finite and nonnegative')
    layers=None
    if bedrock:
        from groundwater_layers import build_groundwater_layers
        geology=pd.read_csv(SOURCE/'Complex.geol',sep=r'\s+',skiprows=1)
        layers=build_groundwater_layers(g,geology,soil_depth_m=.3*parameters['soil_depth_scale'],
            regolith_k_scale=kh_scale,regolith_kv_scale=kv_scale,regolith_sy=parameters['sy'],
            bedrock_thickness_m=bedrock,bedrock_sy=parameters['bedrock_sy'])
        g['groundwater_layers']=layers
    nlay=2 if layers is not None else 1
    workspace=work/'mf6';dt=hours/24;windows=round(days/dt)
    sim=flopy.mf6.MFSimulation(sim_name='shale_hills',sim_ws=workspace,exe_name=str(NATIVE/'bin/mf6'))
    sim.simulation_data.float_precision=17
    flopy.mf6.ModflowTdis(sim,time_units='DAYS',nper=windows,perioddata=[(dt,1,1.)]*windows)
    flopy.mf6.ModflowIms(sim,complexity='COMPLEX',outer_maximum=200,inner_maximum=300,
        csv_outer_output_filerecord='ims_outer.csv',
        outer_dvclose=1e-6,inner_dvclose=1e-7,rcloserecord=1e-6,linear_acceleration='BICGSTAB',
        backtracking_number=20,backtracking_tolerance=1.05,backtracking_reduction_factor=.7,**damping)
    gwf=flopy.mf6.ModflowGwf(sim,modelname='FLOW',save_flows=True,newtonoptions='UNDER_RELAXATION')
    vertices=[(i,*row[1:3]) for i,row in enumerate(g['nodes'])]
    cell2d=[(i,*g['centers'][i],3,*g['tri'][i]) for i in range(g['n'])]
    flopy.mf6.ModflowGwfdisv(gwf,nlay=nlay,ncpl=g['n'],nvert=len(vertices),vertices=vertices,cell2d=cell2d,
        top=interface,botm=layers['botm'] if layers is not None else g['bottom'][None,:],length_units='METERS')
    initial=np.maximum(g['top']-1.,g['bottom']+.1)
    initial_layers=np.broadcast_to(initial,(nlay,g['n'])).copy()
    if initial_head is not None:
        if np.asarray(initial_head).size != nlay*g['n']:
            raise ValueError('Restart must preserve groundwater layer count and grid')
        initial_layers=np.asarray(initial_head).reshape(nlay,g['n']).copy()
        initial=initial_layers[0].copy()
    flopy.mf6.ModflowGwfic(gwf,strt=initial_layers if nlay>1 else initial)
    flopy.mf6.ModflowGwfnpf(gwf,icelltype=1,k=layers['k'] if layers is not None else g['soils'].KSATH.to_numpy()*86400*kh_scale,
        k33=layers['k33'] if layers is not None else g['soils'].KSATV.to_numpy()*86400*kv_scale,
        xt3doptions=True if xt3d else None,save_flows=True)
    flopy.mf6.ModflowGwfsto(gwf,iconvert=1,ss=layers['ss'] if layers is not None else 1e-5,
        sy=layers['sy'] if layers is not None else parameters['sy'],transient={0:True},save_flows=True)
    flopy.mf6.ModflowGwfapi(gwf,pname='EXCHANGE',maxbound=g['n'],save_flows=True)
    # One-way stream drainage: published channel bed elevations and conductance.
    # No imposed stream water supply. Fast runoff joins groundwater drainage at outlet.
    drains=[];connections=[]
    activation=parameters.get('channel_activation','constant')
    if activation not in ('constant','incision'):raise ValueError('Unknown channel activation law')
    for row in riv.itertuples():
        a,b=g['nodes'][row.FROM-1],g['nodes'][row.TO-1]
        length=np.linalg.norm(a[1:3]-b[1:3]);incision={1:.1,2:.3,3:.4,4:.4}[row.SHAPE]
        elevation=(a[4]+b[4])/2-incision
        thickness=.11 if row.MATL==1 else 1.
        conductance=3.71e-5*86400*1.5*length/thickness*parameters['drain_scale']/2
        for cell in (row.LEFT-1,row.RIGHT-1):
            # Perpendicular centroid distance to this triangle's channel edge.
            distance=2*g['area'][cell]/(3*length)
            kh=float(g['soils'].KSATH.iloc[cell])*86400*parameters['gw_k_scale']
            effective=effective_channel_conductance(conductance,kh,interface[cell]-g['bottom'][cell],
                length,distance,parameters.get('channel_resistance','bed_only'))
            bed_elevation=max(elevation,g['bottom'][cell]+.01)
            drains.append(((0,cell),bed_elevation,effective)+((incision,) if activation=='incision' else ()))
            connections.append(dict(reach=row.INDEX,cell=cell+1,elevation_m=bed_elevation,length_m=length,
                centroid_distance_m=distance,bank_thickness_m=interface[cell]-g['bottom'][cell],
                bank_k_m_day=kh,bed_conductance_m2_day=conductance,effective_conductance_m2_day=effective,
                activation_depth_m=incision if activation=='incision' else 0.))
    pd.DataFrame(connections).to_csv(work/'channel_connections.csv',index=False)
    delivery=parameters.get('runoff_delivery','instant_outlet')
    if delivery not in ('instant_outlet','dry_channel'):raise ValueError('Unknown runoff delivery method')
    if delivery=='dry_channel':
        from runoff_delivery import RunoffDelivery
        g['runoff_delivery']=RunoffDelivery(g,riv,pd.DataFrame(connections),parameters['sy'],work)
    activation_options=dict(auxiliary=['DDRN'],auxdepthname='DDRN') if activation=='incision' else {}
    flopy.mf6.ModflowGwfdrn(gwf,pname='CHANNEL',filename='channel.drn',stress_period_data=drains,save_flows=True,**activation_options)
    # Atmospheric seepage face: water reaching land surface leaves groundwater
    # and joins outlet flow. This is not an additional groundwater ET sink.
    flopy.mf6.ModflowGwfdrn(gwf,pname='SEEPAGE',filename='seepage.drn',stress_period_data=[((0,i),g['top'][i],g['area'][i]*100.) for i in range(g['n'])],save_flows=True)
    deep_length=parameters.get('deep_resistance_length_m')
    if deep_length is not None:
        deep_records=deep_exit_records(layers,g['area'],deep_length)
        flopy.mf6.ModflowGwfdrn(gwf,pname='DEEP_EXIT',filename='deep_exit.drn',
            stress_period_data=deep_records,save_flows=True)
        pd.DataFrame([dict(layer=cell[0]+1,cell=cell[1]+1,threshold_head_m=z,
                          conductance_m2_day=c,area_m2=g['area'][cell[1]])
                      for cell,z,c in deep_records]).to_csv(work/'deep_boundary.csv',index=False)
    flopy.mf6.ModflowGwfoc(gwf,head_filerecord='flow.hds',budget_filerecord='flow.cbc',
                          saverecord=[('HEAD','ALL'),('BUDGET','ALL')])
    sim.write_simulation(silent=True)
    assumptions={'geometry':'Published 535 triangles; NAD27 UTM18 inferred; independent boundary agreement documented in data/processed/readiness.json',
        'soil':'Effective upper 0.3 m VIC soil (scaled if specified), three layers. This shallow-root representation is an uncalibrated simplification; fracture-root uptake is not explicit.',
        'storage':'MF6 geometry begins at VIC base and ends at published ZMIN. No overlapping geometric storage. Aquifer becomes confined if head rises above interface.',
        'hydraulics':f'Published soil KSATH times {kh_scale} and KSATV times {kv_scale} used as effective shallow weathered-regolith conductivity; sy={parameters["sy"]} and ss=1e-5 1/m. Parameter values are calibrated/conceptual, not measured aquifer properties.',
        'retention':'Brooks-Corey pressure curve fitted to published van Genuchten retention over 0.3–150 m suction; bulk density implied by source model porosity at particle density 2650 kg/m3.',
        'vegetation':'Published land-cover classes and 2008 monthly LAI; standard VIC canopy priors; roots confined to modeled soil.',
        'routing':'Published 20 channel segments represented as DRN to adjacent cells; land-surface DRN seepage faces use conductance 100 m/day per square metre. Groundwater drainage, seepage and VIC surface runoff give instantaneous small-catchment outlet flow. No SFR, reservoir, or management.',
        'boundaries':'No flow across watershed sides and published base. These are conceptual assumptions requiring evaluation.',
        'clock':'Published forcing clock is UTC (Shi 2012 thesis and solar-noon check). Native simulation retains UTC; analysis converts to observed fixed EST.',
        'groundwater_supply':'VIC upward flux capped before soil storage changes. Rate is half the current local drainable MF6 inventory above a 0.0001 m saturated-thickness cutoff, divided by coupling duration. The cutoff is 100 outer head tolerances; no water is added and MF6 heads are not floored. This conservative approximation ignores future lateral inflow; coupling-duration sensitivity remains necessary.',
        'parameters':parameters,'start':start.isoformat(),'days':days,'coupling_hours':hours}
    assumptions['soil_stress_mode']=parameters.get('soil_stress_mode','legacy')
    assumptions['soil_stress_method']='Legacy: Wcr=0.75, Wpwp=0.30. Retention option: source van Genuchten theta at 33 and 1500 kPa; Wcr=0.7*theta33/porosity, Wpwp=theta1500/porosity. VIC documented convention, not measured stomatal thresholds. See soil_stress_thresholds.csv.'
    assumptions['channel_resistance']=parameters.get('channel_resistance','bed_only')
    assumptions['channel_resistance_method']='Bank-series option: Cbank=Kh*(MF6 top-bottom)*reach length/centroid-to-channel distance; Ceff=1/(1/Cbed+1/Cbank). Full-layer rectangular bank flow is a static approximation, not a measured conductance or an exact unconfined solution. Same streambed geometry, no added water. See channel_connections.csv.'
    assumptions['lai_mode']=parameters.get('lai_mode','repeat_2008')
    assumptions['runoff_delivery']=delivery
    if delivery=='dry_channel':
        assumptions['runoff_delivery_method']='VIC runoff follows terrain-derived channel catchments and source DOWN connectivity. Dry-bed leakage is capped by available runoff, bed conductance times min(bed-head, bed thickness), and half the upper Sy deficit below min(bed, MF6 top). Transferred water enters MF6 API in the same window; only the remainder reaches the outlet. No deletion or fitted seasonal correction.'
        assumptions['runoff_delivery_limitations']='Shallow-film, zero-travel-time approximation with source full bottom width; no dynamic stage, unsaturated channel storage or channel evaporation. Groundwater DRN/seepage exports retain the existing instant-outlet treatment. Initial heads set loss capacity explicitly; coupling-step sensitivity is required.'
    assumptions['observation_reference']=parameters.get('observation_reference','legacy')
    assumptions['mf6_nonlinear_damping']={
        'mode':parameters.get('mf6_damping','default'),
        'overrides':damping,
        'method':'SIMPLE applies 20 percent of each nonlinear head correction; default retains native COMPLEX DBD settings.' if damping else 'Native COMPLEX DBD defaults.',
        'outer_maximum':200,'outer_dvclose_m':1e-6,'inner_dvclose_m':1e-7,'inner_rclose_m3_day':1e-6,
        'reason':'Optional numerical damping of a persistent XT3D nonlinear oscillation. No geometry, conductivity, boundary, initial-condition or acceptance-tolerance changes.',
        'source':'https://modflow6.readthedocs.io/en/latest/_mf6io/sln-ims.html'}
    assumptions['mf6_spatial_discretization']={
        'xt3d':xt3d,'grid':'DISV triangular cells with centroid solution points',
        'method':'XT3D matrix formulation' if xt3d else 'Standard two-point CVFD formulation',
        'reason':'Centroid-to-centroid lines are not necessarily perpendicular to triangular cell faces. USGS documents XT3D for grids violating the CVFD orthogonality requirement. This optional matched test changes the spatial flux approximation without changing K, ET parameters, boundaries or solver tolerances.',
        'source':'https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-npf.html'}
    source_scales={}
    for line in (SOURCE/'Complex.calib').read_text().splitlines():
        fields=line.split()
        if fields and fields[0] in ('KSATH','KSATV','KINF'):
            source_scales[fields[0]]=float(fields[1])
    assumptions['groundwater_conductivity_scaling']={
        'regolith_Kh_scale':kh_scale,'regolith_Kv_scale':kv_scale,
        'independent_Kv_requested':'gw_kv_scale' in parameters,
        'interlayer_connections_present':nlay>1,
        'source_calibration_file':str(SOURCE/'Complex.calib'),
        'source_calibration_multipliers':source_scales,
        'note':'Source-model calibration multipliers are not field measurements or an exact transfer between model formulations. gw_kv_scale changes MF6 regolith K33 only; VIC soil conductivity, interface exchange scale and source bedrock K33 remain separately specified. The current one-layer DISV has no vertical connections or rotated conductivity tensor, so K33 alone has no flow effect there; the independent-Kv experiment requires multiple layers.'}
    if layers is not None:
        assumptions['groundwater_layers']={'count':2,'bedrock_extension_m':bedrock,
            'bedrock_sy':parameters['bedrock_sy'],'bedrock_Kh_m_day':float(layers['k'][1,0]),
            'bedrock_Kv_m_day':float(layers['k33'][1,0]),'bedrock_porosity':float(layers['porosity'][1,0]),
            'interpretation':layers['assumption'],
            'initial_state':'Same initial upper head as the control; deeper head initially equal to upper head. Extra geometric storage is reported, not balanced by changing heads.',
            'coupling':'API remains in upper layer only, with upper-layer head and upper-layer donor inventory. Deeper water reaches it only through native MF6 vertical flow. No direct deep withdrawal by VIC.',
            'dry_cells':'Newton can give upper heads below upper bottom. Dryness is diagnosed separately, with zero upper donor inventory; finite heads and coupled mass balance remain mandatory.',
            'observations':'Uppermost wet-layer head is a diagnostic pressure-head proxy; confined heads are distinguished from a resolved free water table. All layer heads and possible well-completion layers are retained; screen intervals unknown.',
            'vertical_flow':'Native MF6 Newton formulation; no VARIABLECV/PERCHED options, which the bundled MF6 source rejects with Newton.'}
        assumptions['storage']='VIC soil and original shallow regolith retain their boundaries; added bedrock extends below source ZMIN. Layer-specific native STO budgets supply total groundwater storage change.'
        assumptions['boundaries']='No flow on watershed sides and at the deeper model bottom. Added bedrock thickness and basal location are conceptual domain uncertainties.'
    if refinement:
        assumptions['geometry']=f'Published source triangles refined conformingly around reaches9–11; {g["n"]} triangles. Two subdivision levels, piecewise-linear source terrain/base, inherited source soil and vegetation. VIC and MF6 share refined triangles. Source_parent preserves original support; no fitted elevation shifts.'
        assumptions['routing']='Original channel DRN design with refined edge segments and segment-mean source bed elevations. Original incision, bed material and bed-conductance per length retained. No SFR. Surface seepage and runoff remain unchanged formulations.'
    if assumptions['lai_mode'] in ('annual_source','field_2010'):
        assumptions['vegetation']='Published land-cover classes and year-specific source MODIS LAI series. Interpolate bracketed samples at daily noon, average by calendar month, and select annual parameter file at each coupling window. No extrapolation. June2009 has no source record and is interpolated across a40-day gap; August2010 has one record. Source MODIS product/version/QC unspecified. Monthly interpolation within VIC smooths source phenology. All forest classes share this basin series. No observed ET fitting.'
        if assumptions['lai_mode']=='field_2010':
            assumptions['field_lai_provenance']=parameters['field_lai_provenance']
            assumptions['vegetation']+=' May–October 2010 monthly values instead use the fixed field panel. A sample mean is not an area-weighted basin truth; optical LAI may include woody contributions. Native VIC interpolates monthly inputs, including adjacent-month transitions.'
    if deep_length is not None:
        assumptions['boundaries']='No flow on watershed sides. Added head-dependent outward leakage from lower-layer base to an unmodeled deep reservoir; quantified separately from gauged streamflow.'
        assumptions['deep_export']={
            'package':'DEEP_EXIT','resistance_length_m':deep_length,
            'equation':'Qout = (source bedrock Kv * cell area / resistance length) * max(lower head - lower cell bottom, 0)',
            'interpretation':'Exploratory effective vertical leakage, not a measured regional boundary. Resistance length and receiving head surface are assumed. No imposed water withdrawal below the boundary threshold.',
            'limitations':'Field evidence supports deep westward flow and some return to streams. This outlet treats all exported water as bypassing the gauge; it is a structural sensitivity, not proof of the real loss pathway. Confined lower heads can drive more than 0.28 mm/day for a 100 m resistance length.',
            'assessment':'Retain native flux, annual export/P, year-specific streamflow bias, all well errors and storage. Ten percent of precipitation is a broad evidence-screening envelope, not a measured export target or a runtime cap.',
            'source':'https://doi.org/10.2136/vzj2018.04.0092'}
    (work/'model_assumptions.json').write_text(json.dumps(assumptions,indent=2)+'\n')
    paths=[Path(__file__),VIC_EXE,ROOT/'code/vic-supply/vic/vic_run/src/runoff.c',NATIVE/'lib/libmf6.so',BUNDLE/'components/vic-mf6/src/vicmf6/mf6.py',params,SOURCE/'Complex.calib']
    if refinement:
        paths += [ROOT/'mesh_refinement.py']
    if delivery=='dry_channel':paths += [ROOT/'runoff_delivery.py']
    if layers is not None:
        paths += [ROOT/'groundwater_layers.py',SOURCE/'Complex.geol']
    if assumptions['lai_mode'] in ('annual_source','field_2010'):
        paths += [SOURCE/'Complex.lai']+sorted(work.glob('parameters.*.nc'))
    (work/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
    (work/'code').mkdir()
    for filename in ('model.py','analyze.py','gallery.py','run.py','campaign.py'):
        (work/'code'/filename).write_bytes((ROOT/filename).read_bytes())
    for filename in ('mesh_refinement.py','well_reference.py','groundwater_layers.py','runoff_delivery.py'):
        if (ROOT/filename).exists():
            (work/'code'/filename).write_bytes((ROOT/filename).read_bytes())
    layer_arrays={} if layers is None else {f'gw_{key}':layers[key] for key in ('botm','layer_tops','k','k33','sy','ss','porosity')}
    np.savez_compressed(work/'geometry.npz',area=g['area'],top=g['top'],bottom=g['bottom'],interface=interface,
                        initial_head=initial,lat=g['lat'],lon=g['lon'],centers=g['centers'],
                        tri=g['tri'],nodes=g['nodes'],source_parent=g.get('source_parent',np.arange(g['n'])),
                        initial_layer_heads=initial_layers,**layer_arrays)
    return g,domain,params,forcing


def window(work,g,domain,params,forcing,start,hours,step,state,heads,parameters,supply=None):
    folder=work/'vic'/f'{step:06d}';folder.mkdir(parents=True)
    end=start+timedelta(hours=hours)
    params=parameter_file(params,start,parameters)
    np.savetxt(folder/'heads.txt',np.column_stack([g['lat'],g['lon'],heads]),fmt='%.16g')
    lines=[f'MODEL_STEPS_PER_DAY 24','SNOW_STEPS_PER_DAY 24','RUNOFF_STEPS_PER_DAY 24',
        f'STARTYEAR {start.year}',f'STARTMONTH {start.month}',f'STARTDAY {start.day}',f'STARTSEC {start.hour*3600}',f'NRECS {hours}',
        'CALENDAR PROLEPTIC_GREGORIAN','FULL_ENERGY TRUE','FROZEN_SOIL FALSE',f'DOMAIN {domain}',
        'DOMAIN_TYPE LAT lat','DOMAIN_TYPE LON lon','DOMAIN_TYPE MASK mask','DOMAIN_TYPE AREA area','DOMAIN_TYPE FRAC frac',
        'DOMAIN_TYPE YDIM y','DOMAIN_TYPE XDIM x',f'FORCING1 {forcing}',
        'FORCE_TYPE AIR_TEMP tas','FORCE_TYPE PREC prcp','FORCE_TYPE PRESSURE pres','FORCE_TYPE SWDOWN dswrf',
        'FORCE_TYPE LWDOWN dlwrf','FORCE_TYPE VP vp','FORCE_TYPE WIND wind',f'PARAMETERS {params}',
        'SNOW_BAND TRUE','BASEFLOW ARNO','JULY_TAVG_SUPPLIED FALSE','ORGANIC_FRACT FALSE','LAI_SRC FROM_VEGPARAM','NODES 3',
        f'RESULT_DIR {folder}','OUTFILE hydro',f'AGGFREQ NHOURS {hours}','OUT_FORMAT NETCDF4','COMPRESS 1',
        f'STATENAME {folder}/state',f'STATEYEAR {end.year}',f'STATEMONTH {end.month}',f'STATEDAY {end.day}',
        f'STATESEC {end.hour*3600}','STATE_FORMAT NETCDF4_CLASSIC']
    if state is not None:lines.append(f'INIT_STATE {state}')
    names=output_fields(parameters)
    lines.extend(f'OUTVAR {name} %.10g OUT_TYPE_DOUBLE 1' for name in names)
    (folder/'global.txt').write_text('\n'.join(lines)+'\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('VIC_GW_')}
    # Strip parent MPI process metadata before starting a separate singleton VIC.
    env={k:v for k,v in env.items() if not k.startswith(('OMPI_','PMIX_','PMI_'))}
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VIC_ALLOW_PARTIAL_DAY='1',VIC_GW_FORMULATION='head',
        VIC_GW_REFERENCE_DEPTH='base',VIC_GW_HEAD_FILE=str(folder/'heads.txt'),VIC_GW_EXCHANGE_LENGTH_M='.3',
        VIC_GW_TEST_KA_SCALE=str(parameters['exchange_scale']),VIC_GW_MAX_DRAIN_FRACTION='1')
    if supply is not None:
        np.savetxt(folder/'upward_supply.txt',np.column_stack([g['lat'],g['lon'],supply]),fmt='%.17g')
        env['VIC_GW_MAX_UPWARD_FILE']=str(folder/'upward_supply.txt')
    # Independent singleton launches must never share Open MPI's session directory.
    # Keep this node-local path short enough for Unix-domain socket names.
    with tempfile.TemporaryDirectory(prefix='sh-vic-',dir='/tmp') as mpi_tmp, (folder/'vic.log').open('w') as log:
        env.update(TMPDIR=mpi_tmp,OMPI_MCA_orte_tmpdir_base=mpi_tmp)
        subprocess.run([str(VIC_EXE),'-g',str(folder/'global.txt')],env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    files=list(folder.glob('hydro*.nc'));states=list(folder.glob('state*.nc'))
    assert len(files)==len(states)==1
    with nc.Dataset(files[0]) as d:
        values={name:np.asarray(d[name][0])[...,0,:] for name in names}
    assert all(np.isfinite(v).all() for v in values.values())
    if parameters.get('process_diagnostics',False):
        np.testing.assert_allclose(sum(values[k] for k in ET_COMPONENTS),values['OUT_EVAP'],rtol=1e-8,atol=1e-7)
        np.testing.assert_allclose(values['OUT_RAINF']+values['OUT_SNOWF'],values['OUT_PREC'],rtol=1e-8,atol=1e-7)
    return values,states[0]


def write_timeseries(work,rows):
    temporary=work/f'timeseries.{os.getpid()}.tmp'
    pd.DataFrame(rows).to_csv(temporary,index=False)
    temporary.replace(work/'timeseries.csv')


def run(name='pilot-7d',start='2009-04-01',days=7,hours=6,overrides=None,restart_from=None,initial_checkpoint=None):
    parameters={**DEFAULTS,**(overrides or {})}
    start=datetime.fromisoformat(start);work=ROOT/'runs'/name
    initial_head=None;initial_state=None
    if initial_checkpoint is not None:
        if restart_from is not None:raise ValueError('Choose one checkpoint mechanism')
        initial_head=np.load(initial_checkpoint['heads'],allow_pickle=False).copy()
        initial_state=Path(initial_checkpoint['vic_state']).resolve()
        if not initial_state.is_file() or not np.isfinite(initial_head).all():
            raise ValueError('Both finite groundwater heads and a complete VIC state are required')
    if restart_from:
        previous=ROOT/'runs'/restart_from
        previous_status=json.loads((previous/'status.json').read_text())
        completed=previous_status['completed_windows']
        start=datetime.fromisoformat(previous_status['date'])
        restart_heads=previous/('layer_heads.npy' if (previous/'layer_heads.npy').exists() else 'heads.npy')
        initial_head=np.load(restart_heads,mmap_mode='r')[completed-1].copy()
        initial_state=next((previous/'vic'/f'{completed-1:06d}').glob('state*.nc'))
    g,domain,params,forcing=build(work,start,days,hours,parameters,initial_head)
    if initial_checkpoint is not None:
        (work/'checkpoint_source.json').write_text(json.dumps({'heads':str(initial_checkpoint['heads']),
            'vic_state':str(initial_state),'forcing_start':start.isoformat(),
            'purpose':'Explicit complete-state initialization; forcing date retained for documented cyclic spinup or continuation.'},indent=2))
    if restart_from:(work/'checkpoint_source.json').write_text(json.dumps({'source':restart_from,'state':str(initial_state),'date':start.isoformat(),'purpose':'Controlled replay with corrected supply law; not merged with original trajectory'},indent=2))
    sys.path.insert(0,str(BUNDLE/'components/vic-mf6/src'))
    from mpi4py import MPI
    from vicmf6.config import Mf6Config
    from vicmf6.mf6 import Mf6Runtime
    dt=hours/24;steps=round(days/dt)
    boundaries=tuple(np.cumsum(np.full(steps,dt)))
    config=Mf6Config(workspace=work/'mf6',library=NATIVE/'lib/libmf6.so',simulation_namefile='mfsim.nam',start_time=start,
        api_packages={'FLOW':'EXCHANGE'},solution_ids={'FLOW':1},total_time_days=float(days),
        time_step_boundaries_days=boundaries,max_solve_iterations=200)
    runtime=Mf6Runtime(config,model_name='FLOW',coupled_nodes=np.arange(1,g['n']+1),logger=logging.getLogger('shale_hills'))
    status={'name':name,'status':'running','pid':os.getpid(),'started':datetime.now().astimezone().isoformat(),
            'run':str(work),'completed_windows':0,'total_windows':steps,'days':days,'coupling_hours':hours}
    def save():
        for p in [work/'status.json',ROOT/'analysis/run_status.json']:
            temp=p.with_suffix(f'.{os.getpid()}.tmp');temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(p)
    save();state=initial_state;rows=[];clock=time.monotonic()
    heads=np.lib.format.open_memmap(work/'heads.npy',mode='w+',dtype='float64',shape=(steps,g['n']))
    layers=g.get('groundwater_layers')
    layer_output=None;wet_head_output=None
    if layers is not None:
        from groundwater_layers import upper_layer_supply_mm_day, diagnose_water_table
        layer_output=np.lib.format.open_memmap(work/'layer_heads.npy',mode='w+',dtype='float64',shape=(steps,2,g['n']))
        wet_head_output=np.lib.format.open_memmap(work/'water_table_heads.npy',mode='w+',dtype='float64',shape=(steps,g['n']))
    fields=nc.Dataset(work/'fields.nc','w')
    fields.createDimension('time',steps);fields.createDimension('cell',g['n']);fields.createDimension('layer',3)
    for key in output_fields(parameters):
        dims=('time','layer','cell') if key=='OUT_SOIL_MOIST' else ('time','cell')
        # Each window is written and synced once: avoid recompressing thousands
        # of previous/fill records with NetCDF's automatic large time chunks.
        chunks=(1,3,g['n']) if key=='OUT_SOIL_MOIST' else (1,g['n'])
        fields.createVariable(key,'f8',dims,zlib=True,complevel=1,chunksizes=chunks)
    delivery=g.get('runoff_delivery')
    if delivery is not None:
        fields.createVariable('CHANNEL_REINFILTRATION','f8',('time','cell'),zlib=True,complevel=1,chunksizes=(1,g['n']))
    profile={key:0. for key in ('vic','mf6','diagnostics','field_write','netcdf_sync',
                               'head_flush','timeseries_write','cleanup','status_write','dashboard','stdout')}
    try:
        runtime.initialize(MPI.COMM_SELF.py2f())
        interface=g['top']-.3*parameters['soil_depth_scale']
        for step in range(steps):
            t=time.monotonic();native_head=runtime.current_head();head=native_head[:g['n']]
            # Supply-bound capillary rise uses only local drainable inventory,
            # retaining half for lateral drainage; no assumed future inflow.
            saturated=np.maximum(np.minimum(head,interface)-g['bottom'],0.)
            # Do not request capillary withdrawal from a water column within
            # 100 solver head tolerances of dry (0.1 mm saturated thickness).
            supply=.5*parameters['sy']*np.maximum(saturated-1e-4,0.)*1000/dt
            if layers is not None:
                supply=upper_layer_supply_mm_day(native_head,layers,dt)
            if parameters.get('supply_mode')=='disabled':supply=None
            if parameters.get('supply_mode')=='zero':supply=np.zeros(g['n'])
            values,newstate=window(work,g,domain,params,forcing,start+timedelta(hours=step*hours),hours,step,state,head-interface,parameters,supply)
            vic_seconds=time.monotonic()-t;t=time.monotonic()
            volume=values['OUT_GW_EXCHANGE']*.001*g['area']
            if supply is not None and np.any(-volume > supply*.001*g['area']*dt+1e-8):
                raise RuntimeError('VIC exceeded groundwater donor budget')
            runoff_volume=values['OUT_RUNOFF']*.001*g['area']
            routed_runoff=float(runoff_volume.sum());reinfiltration=np.zeros(g['n'])
            if delivery is not None:
                routed_runoff,reinfiltration=delivery.route(runoff_volume,head,dt)
            native_volume=np.zeros_like(native_head);native_volume[:g['n']]=volume+reinfiltration
            result=runtime.advance_to(boundaries[step],native_volume,api_tolerance_m3_per_day=1e-6)
            mf6_seconds=time.monotonic()-t
            upper_head=result.head_m[:g['n']]
            profile['vic']+=vic_seconds;profile['mf6']+=mf6_seconds;t=time.monotonic()
            drain=runtime.xmi.get_value_ptr(runtime.xmi.get_var_address('SIMVALS','FLOW','CHANNEL')).copy()
            seepage=runtime.xmi.get_value_ptr(runtime.xmi.get_var_address('SIMVALS','FLOW','SEEPAGE')).copy()
            deep_export=0.
            if parameters.get('deep_resistance_length_m') is not None:
                deep=runtime.xmi.get_value_ptr(runtime.xmi.get_var_address('SIMVALS','FLOW','DEEP_EXIT')).copy()
                if not np.isfinite(deep).all() or np.any(deep > 1e-8):
                    raise RuntimeError('Deep boundary returned invalid or inward flow')
                deep_export=float(-deep.sum()*dt)
            row={'date':(start+timedelta(hours=(step+1)*hours)).isoformat(),'elapsed_days':(step+1)*dt,
                 'vic_seconds':vic_seconds,'mf6_seconds':mf6_seconds,'api_error_m3_day':result.maximum_api_error_m3_per_day,
                 'head_change_m':float(np.max(np.abs(result.head_m-native_head))),
                 'channel_drain_m3':float(-drain.sum()*dt),
                 'surface_seepage_m3':float(-seepage.sum()*dt),
                 'deep_export_m3':deep_export,
                 'max_above_land_m':float(np.max(upper_head-g['top'])),
                 'min_above_bottom_m':float(np.min(upper_head-g['bottom'])),
                 'max_vic_water_error_mm':float(np.max(np.abs(values['OUT_WATER_ERROR'])))}
            for key,value in values.items():
                if value.ndim==1:row[key+'_m3']=float(np.dot(value*.001,g['area']))
            row['soil_storage_m3']=float(np.dot(values['OUT_SOIL_MOIST'].sum(axis=0)*.001,g['area']))
            for layer,moisture in enumerate(values['OUT_SOIL_MOIST'],1):
                row[f'soil_layer_{layer}_storage_m3']=float(np.dot(moisture*.001,g['area']))
            row['routed_runoff_m3']=routed_runoff
            row['runoff_reinfiltration_m3']=float(reinfiltration.sum())
            row['api_exchange_m3']=float(volume.sum()+reinfiltration.sum())
            row['outlet_m3']=row['channel_drain_m3']+row['surface_seepage_m3']+routed_runoff
            if row['max_vic_water_error_mm']>1e-4:raise RuntimeError('VIC water balance exceeds 1e-4 mm/window')
            if layers is None and row['min_above_bottom_m'] < -.01:raise RuntimeError('Groundwater withdrawal exceeds modeled donor storage')
            if layers is not None:
                water_table=diagnose_water_table(result.head_m,layers)
                row['dry_upper_cells']=int(water_table['top_layer_dry'].sum())
                row['dry_columns']=int((water_table['layer_0based']<0).sum())
                row['confined_uppermost_wet_cells']=int(water_table['uppermost_wet_layer_confined'].sum())
                row['min_bedrock_head_above_bottom_m']=float(np.min(result.head_m[g['n']:]-layers['botm'][1]))
            profile['diagnostics']+=time.monotonic()-t;t=time.monotonic()
            rows.append(row);heads[step]=upper_head
            if layers is not None:
                layer_output[step]=result.head_m.reshape(2,g['n'])
                wet_head_output[step]=water_table['uppermost_saturated_head_m']
            for key,value in values.items():fields[key][step]=value
            if delivery is not None:fields['CHANNEL_REINFILTRATION'][step]=reinfiltration*1000/g['area']
            profile['field_write']+=time.monotonic()-t;t=time.monotonic()
            fields.sync()
            profile['netcdf_sync']+=time.monotonic()-t;t=time.monotonic()
            heads.flush()
            if layer_output is not None:
                layer_output.flush();wet_head_output.flush()
            profile['head_flush']+=time.monotonic()-t;t=time.monotonic()
            oldstate=state
            state=newstate
            if row['date'] in parameters.get('diagnostic_checkpoints',[]):
                checkpoint=work/'checkpoints'/row['date'][:10];checkpoint.mkdir(parents=True,exist_ok=False)
                np.save(checkpoint/'heads.npy',result.head_m)
                shutil.copy2(state,checkpoint/'vic_state.nc')
            if (step+1)*hours%24==0 or step==steps-1:write_timeseries(work,rows)
            profile['timeseries_write']+=time.monotonic()-t;t=time.monotonic()
            # Compact fields retain all spatial outputs; keep only current and
            # month-end VIC restart states, plus the first window for inspection.
            if oldstate is not None and oldstate.is_relative_to(work) and step>1 and (start+timedelta(hours=step*hours)).day!=1:oldstate.unlink(missing_ok=True)
            if step>0:
                for output in state.parent.glob('hydro*.nc'):output.unlink()
            profile['cleanup']+=time.monotonic()-t;t=time.monotonic()
            status.update(completed_windows=step+1,date=row['date'],seconds=time.monotonic()-clock,latest=row);save()
            profile['status_write']+=time.monotonic()-t;t=time.monotonic()
            if (step+1)*hours%24==0:
                from analyze import dashboard
                dashboard()
            profile['dashboard']+=time.monotonic()-t;t=time.monotonic()
            print(f'{name}: {row["date"]}; {step+1}/{steps}; Q={row["outlet_m3"]/dt:.3f} m3/day; VIC {vic_seconds:.2f}s MF6 {mf6_seconds:.2f}s',flush=True)
            profile['stdout']+=time.monotonic()-t
        status['status']='completed'
    except BaseException as error:
        status.update(status='failed',error=str(error));raise
    finally:
        fields.close();runtime.finalize();status['seconds']=time.monotonic()-clock
        if rows:write_timeseries(work,rows)
        save()
        (work/'runtime_profile.json').write_text(json.dumps(dict(seconds=profile,
            wall_seconds=status['seconds'],unclassified_seconds=status['seconds']-sum(profile.values()),
            output_chunks='One exchange window per compressed chunk',completed_windows=len(rows)),indent=2)+'\n')
    return work
