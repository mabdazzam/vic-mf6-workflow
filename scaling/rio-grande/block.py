"""One block: one fresh simulation of every layout on one exclusive node.

Usage: block.py BLOCK [DAYS]. Layouts run in a seeded order that differs by
block. Each rank's core is checked against the planned placement. A failed
layout is recorded and the block continues.
"""
import json
import os
import random
import re
import socket
import subprocess
import sys
from pathlib import Path

from placement import cpu_groups

here = Path(__file__).resolve().parent
block = int(sys.argv[1])
days = int(sys.argv[2]) if len(sys.argv) > 2 else 365
bounds = os.environ.get('BENCH_EXCHANGE_BOUNDS', 'physical')
layouts = [(1, 1), (1, 2), (1, 4), (1, 8), (1, 16), (1, 24), (1, 28), (2, 1), (4, 1), (8, 1)]
if os.environ.get('BENCH_LAYOUTS'):
    layouts = [tuple(map(int, item.split('/'))) for item in os.environ['BENCH_LAYOUTS'].split(',')]
order = layouts.copy()
random.Random(20261217 + block).shuffle(order)
suite = here / 'results' / os.environ['SLURM_JOB_ID']
suite.mkdir(parents=True)
(suite / 'design.json').write_text(json.dumps(dict(
    block=block, days=days, exchange_bounds=bounds, host=socket.gethostname(), order=order,
    lscpu=subprocess.check_output(['lscpu'], text=True),
    affinity=sorted(os.sched_getaffinity(0))), indent=2))
status = []
for v, m in order:
    outer, land = cpu_groups(v, m)
    label = f'rio2010-v{v}-m{m}-{bounds}'
    run = subprocess.run([sys.executable, str(here / 'regional.py'), str(v), str(m), str(days), str(block)])
    sample = suite / label / f'b{block}'
    ok = run.returncode == 0
    if ok:
        log = (sample / f'r{block}.log').read_text(errors='replace')
        observed = {(g, int(r), int(c)) for g, r, c in
                    re.findall(r'affinity BENCH_(OUTER|VIC)_CPUS rank=(\d+) cpus=\{(\d+)\}', log)}
        expected = {(g, i, c) for g, cores in [('OUTER', outer), ('VIC', land)] for i, c in enumerate(cores)}
        ok = observed == expected
    status.append(dict(vic=v, mf6=m, returncode=run.returncode, placement_verified=ok))
    (suite / 'status.json').write_text(json.dumps(status, indent=2))
    print('Finished', block, v, m, 'ok' if ok else 'FAILED', flush=True)
