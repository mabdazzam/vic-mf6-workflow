"""Connect the archived regional management driver to the persistent CESM workers."""
import importlib.util
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

root = Path(os.environ['CESM_BENCH_ROOT'])
package = root/'src/vicmf6'
# Keep the archived regional groundwater interfaces and their imports intact.
spec = importlib.util.spec_from_file_location('cesm_release', package/'__init__.py',
                                               submodule_search_locations=[str(package)])
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
from cesm_release.config.records import VicConfig
from cesm_release.vic.cesm import VicCesmRuntime


class RegionalLand(VicCesmRuntime):
    def __init__(self, config, table, *, logger):
        fields=asdict(config)
        # Bounded exchange (VIC_GW_EXCHANGE_BOUNDS) is read by VIC's runoff.c.
        fields['environment']={**fields['environment'],
            'VIC_GW_EXCHANGE_BOUNDS':os.environ.get('BENCH_EXCHANGE_BOUNDS','physical')}
        cfg=VicConfig(**fields, backend='cesm', library=root/'libvic_rio2010.so')
        cfg.outputs_directory.mkdir(parents=True,exist_ok=True)
        cfg.exchange_directory.mkdir(parents=True,exist_ok=True)
        super().__init__(cfg,table,logger=logger)
        self.global_lines.append('HISTFREQ NDAYS 1')

    def initial_state(self):
        return self.config.initial_state

    def run_window(self, prepared):
        w, _ = prepared
        result=super().run_window(prepared)
        # The regional controller adds irrigation to tomorrow's forcing on disk.
        self.forcing.close()
        self.forcing = self.forcing_year = None
        state=self.config.exchange_directory/'cesm'/w.end.strftime('state.%Y%m%d_00000.nc')
        if not state.is_file():
            raise FileNotFoundError(state)
        return replace(result,state_file=state)

    def history(self, window):
        return sorted(self.config.outputs_directory.glob(window.start.strftime('fluxes.%Y-%m-%d*.nc')))
