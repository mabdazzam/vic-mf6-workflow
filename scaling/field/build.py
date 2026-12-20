"""Apply each archived site's VIC behavior only to its own benchmark library."""
from pathlib import Path
import shutil
import subprocess
import sys

root = Path.cwd()
site = sys.argv[1]
work = root/'field'/site
work.mkdir(exist_ok=True)
source = work/'vic'
shutil.copytree(root/'vic', source, dirs_exist_ok=True)
bridge = (root/'native/vic_cesm_bridge.c').read_text()
if site == 'shale':
    # Saturated thickness, specific yield and the 50% reserve follow the original
    # upper_layer_supply_mm_day. Scale the interval inventory to one VIC step.
    limits = """
static double *field_properties, *supply_per_step;
double field_upper_supply(soil_con_struct *cell) {
    return supply_per_step[cell - soil_con];
}
static void update_upper_supply(const double *heads, int n, int steps) {
    if (!field_properties) {
        FILE *f = fopen(getenv("SHALE_AQUIFER"), "r");
        if (!f) { log_err("Cannot open Shale Hills aquifer table"); }
        field_properties = calloc(4*n, sizeof(double));
        supply_per_step = calloc(local_domain.ncells_active, sizeof(double));
        for (int k=0; k<4*n; ++k)
            if (fscanf(f, "%lf", &field_properties[k]) != 1) { log_err("Incomplete aquifer table"); }
        fclose(f);
    }
    for (size_t i=0; i<local_domain.ncells_active; ++i) {
        size_t j = local_domain.locations[i].io_idx;
        double *p = field_properties + 4*j;
        double saturated = fmin(heads[j] + p[0], p[1]) - p[2];
        supply_per_step[i] = 500.0*p[3]*fmax(saturated-1e-4, 0.0)/steps;
    }
}
"""
    bridge = bridge.replace('static vic_clock clock_state;',limits+'\nstatic vic_clock clock_state;')
    bridge = bridge.replace('    /* Close the history record','    update_upper_supply(heads, n, steps);\n    /* Close the history record')
    runoff = source/'vic_run/src/runoff.c'
    s=runoff.read_text()
    key='                liq[lindex] -= dt_gw_exchange;'
    assert s.count(key)==1
    runoff.write_text(s.replace(key,'                extern double field_upper_supply(soil_con_struct *);\n                dt_gw_exchange = fmax(dt_gw_exchange, -field_upper_supply(soil_con));\n'+key))
else:
    # The archived regional controller reads daily soil and snow states to
    # calculate irrigation and runon. CESM's native clock can emit that state.
    bridge=bridge.replace('    return vic_cesm_run(&clock_state);','    clock_state.state_flag = true;\n    return vic_cesm_run(&clock_state);')
    # The Image driver applies the minimum-canopy rule after loading monthly
    # vegetation. CESM checks before loading it and then overwrites the result.
    force_file=source/'drivers/cesm/src/vic_force.c'
    force=force_file.read_text()
    marker='                // not the correct way to calculate average albedo'
    assert force.count(marker)==1
    force=force.replace(marker, '''                for (j = 0; j < NF; j++) {
                    if (veg_hist[i][vidx].fcanopy[j] < MIN_FCANOPY ||
                        veg_hist[i][vidx].LAI[j] == 0) {
                        veg_hist[i][vidx].fcanopy[j] = 0;
                        veg_hist[i][vidx].LAI[j] = 0;
                    }
                }
''' + marker)
    force_file.write_text(force)
    shutil.copyfile(root/'field/regional_canopy.c', source/'vic_run/src/func_canopy_energy_bal.c')
(work/'vic_cesm_bridge.c').write_text(bridge)
shutil.copyfile(root/'native/build_cesm.sh',work/'build_cesm.sh')
subprocess.run(['sh',str(work/'build_cesm.sh'),str(source),str(root/f'libvic_{site}.so')],check=True)
