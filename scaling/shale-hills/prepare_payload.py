"""Freeze two field workloads for timings of the production CESM backend."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

root = Path(__file__).resolve().parent
payload = root / 'payload'
studies = root.parent
shale = studies / 'shale_hills'
source = shale / 'benchmarks/scaling-v2'
fixture = shale / 'coupling-optimization/cesm-minimal/framework-integration'
lower = studies / 'lower_rio_grande'
replay = lower / 'runs/coupled-daily-19810101-2026-11-13T07-04-01.489516_00-00'
spec = importlib.util.spec_from_file_location('field_scaling', source / 'run.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
sys.path.insert(0, str(source / 'source'))


def land(site, global_file, files, records):
    dst = payload / site
    for name, file in files.items():
        shutil.copyfile(file, dst / name)
    lines = global_file.read_text().splitlines()
    lines = [s for s in lines if s.split(' ', 1)[0] not in ('NRECS','ENDYEAR','ENDMONTH','ENDDAY','RESULT_DIR')]
    paths = {'FORCING1': 'forcing.', 'DOMAIN': 'domain.nc', 'PARAMETERS': 'parameters.nc'}
    lines = [s.split()[0] + ' @SITE@/' + paths[s.split()[0]] if s and s.split()[0] in paths else s for s in lines]
    (dst/'global.in').write_text('\n'.join(lines + [f'NRECS {records}', 'RESULT_DIR @WORK@'])+'\n')


land('shale', fixture/'global.txt', {n: shale/'coupling-optimization/shared'/n for n in
    ('domain.nc', 'parameters.nc', 'forcing.2008.nc')}, 366*24)
single = pd.read_csv(fixture/'cesm-v1-m1/exchange.csv')
for workers in (1,4,8):
    dst = payload/'shale'/f'm{workers}'
    mapping = driver.build_mf6(dst,'coupled',workers,366).set_index('cell')
    rows = single.copy()
    rows['mf6_model'] = rows.vic_id.map(mapping.model)
    rows['mf6_node'] = rows.vic_id.map(mapping.local_cell) + 1
    rows.to_csv(dst/'exchange.csv', index=False)

(payload/'shale/settings.json').write_text(json.dumps(dict(interval=.125,length=.3,conductivity=.02472991439530846,windows=2928),indent=2)+'\n')
