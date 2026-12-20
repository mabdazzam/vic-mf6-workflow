"""Use one hardware thread per physical core, with fixed controller and component leaders."""
import os
from pathlib import Path

def cpu_groups(vic, groundwater):
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        top = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = (int((top/'physical_package_id').read_text()), int((top/'core_id').read_text()))
        physical.setdefault(key, cpu)
    cores = [physical[k] for k in sorted(physical)]
    needed = 1 + vic + groundwater
    if len(cores) < needed:
        raise RuntimeError(f'{needed} physical cores required, got {cores}')
    # Both series retain the lead VIC and MF6 cores used by the baseline.
    outer = [cores[0], cores[2], *cores[3:2+groundwater]]
    land = [cores[1], *cores[2+groundwater:needed]]
    assert len(set(outer + land)) == needed
    return outer, land
