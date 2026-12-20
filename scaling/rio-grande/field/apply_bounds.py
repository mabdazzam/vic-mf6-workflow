"""Add the bounded exchange option (VIC_GW_EXCHANGE_BOUNDS) to a VIC source tree.

The function text is copied verbatim from the VIC fork
(vic_run/src/calc_groundwater_exchange.c, bound_groundwater_exchange_head).
Usage: python3 apply_bounds.py VIC_DIR BOUND_FUNCTION_C
"""
import sys
from pathlib import Path

vic, function = Path(sys.argv[1]), Path(sys.argv[2]).read_text()


def patch(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old[:60])
    path.write_text(text.replace(old, new))


source = vic / "vic_run/src/calc_groundwater_exchange.c"
text = source.read_text()
assert "bound_groundwater_exchange_head" not in text
source.write_text(text.rstrip("\n") + "\n\n" + function.rstrip("\n") + "\n")

patch(vic / "vic_run/include/vic_run.h",
      "double calc_groundwater_exchange_head(const soil_con_struct *, size_t,\n"
      "                                      double, double, double, double,\n"
      "                                      double, double, double, size_t);",
      "double calc_groundwater_exchange_head(const soil_con_struct *, size_t,\n"
      "                                      double, double, double, double,\n"
      "                                      double, double, double, size_t);\n"
      "double bound_groundwater_exchange_head(const soil_con_struct *, size_t,\n"
      "                                       double, double, double, size_t,\n"
      "                                       double);")

runoff = vic / "vic_run/src/runoff.c"
patch(runoff, "    bool                       gw_head_formulation;\n",
      "    bool                       gw_head_formulation;\n"
      "    bool                       gw_exchange_bounds = false;\n"
      "    const char                *gw_bounds_env;\n")
patch(runoff, '            get_environment_double("VIC_GW_MAX_DRAIN_FRACTION", 0.01);\n',
      '            get_environment_double("VIC_GW_MAX_DRAIN_FRACTION", 0.01);\n'
      '\n'
      '        gw_bounds_env = getenv("VIC_GW_EXCHANGE_BOUNDS");\n'
      "        if (gw_bounds_env != NULL && gw_bounds_env[0] != '\\0' &&\n"
      '            strcmp(gw_bounds_env, "off") != 0) {\n'
      '            if (strcmp(gw_bounds_env, "physical") != 0) {\n'
      '                log_err("VIC_GW_EXCHANGE_BOUNDS must be \'off\' or \'physical\'.");\n'
      '            }\n'
      '            gw_exchange_bounds = true;\n'
      '        }\n')
patch(runoff,
      "                            gw_max_drain_fraction,\n"
      "                            global_param.runoff_steps_per_day);\n"
      "                }\n"
      "                else {\n",
      "                            gw_max_drain_fraction,\n"
      "                            global_param.runoff_steps_per_day);\n"
      "                    if (gw_exchange_bounds) {\n"
      "                        dt_gw_exchange = bound_groundwater_exchange_head(\n"
      "                            soil_con, lindex, liq[lindex],\n"
      "                            gw_reference_depth_m, gw_external_head_m,\n"
      "                            global_param.runoff_steps_per_day,\n"
      "                            dt_gw_exchange);\n"
      "                    }\n"
      "                }\n"
      "                else {\n")
print("patched", vic)
