"""Explicit two-layer conceptual test; source regolith and VIC geometry unchanged.

The added bedrock thickness and specific yield are assumptions, not measured
extensions of the published ZMIN surface. These helpers do not select a well
layer by fit and do not make lower-layer water instantly available to VIC.
"""
import numpy as np


def build_groundwater_layers(g, geology, *, soil_depth_m, regolith_k_scale,
                             regolith_sy, bedrock_thickness_m, bedrock_sy,
                             specific_storage=1e-5, regolith_kv_scale=None):
    """Return MF6 arrays with shape (2, ncpl); all conceptual priors explicit."""
    if regolith_kv_scale is None:
        regolith_kv_scale = regolith_k_scale
    if not np.all(np.isfinite([soil_depth_m, regolith_k_scale, regolith_kv_scale, regolith_sy,
                              bedrock_thickness_m, bedrock_sy, specific_storage])):
        raise ValueError("Layer inputs must be finite")
    if min(soil_depth_m, regolith_k_scale, regolith_kv_scale, regolith_sy, bedrock_thickness_m, bedrock_sy) <= 0 or specific_storage < 0:
        raise ValueError("Layer thickness, conductivity scale and yield must be positive")
    geol = geology.set_index("INDEX") if "INDEX" in geology.columns else geology
    rock = geol.loc[g["att"].GEOL].reset_index()
    interface = np.asarray(g["top"]) - soil_depth_m
    base = np.asarray(g["bottom"])
    tops = np.stack([interface, base])
    bottoms = np.stack([base, base - bedrock_thickness_m])
    porosity = np.stack([g["soils"].MAXSMC.to_numpy(), rock.MAXSMC.to_numpy()])
    sy = np.stack([np.full(g["n"], regolith_sy), np.full(g["n"], bedrock_sy)])
    k = np.stack([g["soils"].KSATH.to_numpy() * regolith_k_scale, rock.KSATH.to_numpy()]) * 86400
    k33 = np.stack([g["soils"].KSATV.to_numpy() * regolith_kv_scale, rock.KSATV.to_numpy()]) * 86400
    if not all(np.all(np.isfinite(a)) for a in (tops, bottoms, porosity, sy, k, k33)):
        raise ValueError("Source geometry and hydraulic values must be finite")
    if np.any(tops <= bottoms) or np.any(k <= 0) or np.any(k33 <= 0):
        raise ValueError("Every groundwater layer requires positive thickness and conductivity")
    if np.any(porosity <= 0) or np.any(porosity > 1) or np.any(sy > porosity):
        raise ValueError("Specific yield must not exceed source porosity")
    return dict(top=interface.copy(), botm=bottoms, layer_tops=tops,
                k=k, k33=k33, sy=sy, ss=np.full_like(sy, specific_storage),
                porosity=porosity, nlay=2, ncpl=g["n"],
                assumption="Added bedrock thickness/Sy and both layers' Ss are conceptual priors. Source geology K/porosity are assigned below ZMIN as an uncertainty test, not a measured geological extension.")


def layer_heads(heads, layers):
    """Normalize native layer-major heads; reject finite MF6 sentinel values."""
    values = np.asarray(heads, dtype=float)
    expected = layers["botm"].shape
    if values.size != np.prod(expected) or (values.ndim != 1 and values.shape != expected):
        raise ValueError(f"Expected {np.prod(expected)} native heads, got {values.size}")
    if not np.all(np.isfinite(values) & (np.abs(values) < 1e20)):
        raise ValueError("Invalid or dry-sentinel heads require explicit native-state handling")
    return values.reshape(expected)


def saturated_thickness(heads, layers):
    """Geometric saturation only; does not reproduce MF6's full storage budget."""
    h = layer_heads(heads, layers)
    return np.clip(h - layers["botm"], 0, layers["layer_tops"] - layers["botm"])


def upper_layer_supply_mm_day(heads, layers, dt_days, *, reserve_fraction=.5,
                              dry_thickness_m=1e-4):
    """Cap VIC withdrawal using only directly connected upper-layer inventory.

    Vertical inflow from bedrock must be supplied by MF6's connection solve.
    It is never added in advance to the upper donor budget.
    """
    if not np.isfinite(dt_days) or dt_days <= 0:
        raise ValueError("Coupling duration must be finite and positive")
    if not np.isfinite(reserve_fraction) or not 0 <= reserve_fraction <= 1:
        raise ValueError("Reserve fraction must be between zero and one")
    if not np.isfinite(dry_thickness_m) or dry_thickness_m < 0:
        raise ValueError("Dry thickness must be finite and nonnegative")
    wet = np.maximum(saturated_thickness(heads, layers)[0] - dry_thickness_m, 0)
    return (1 - reserve_fraction) * layers["sy"][0] * wet * 1000 / dt_days


def diagnose_water_table(heads, layers, *, dry_thickness_m=1e-4):
    """Separate layer heads, uppermost wet-layer head and resolved water table.

    If the uppermost wet layer is confined, its pressure head is retained but
    a free water table inside that layer is not asserted. A water table above
    the MF6 top can be in VIC's soil and needs a separate soil-state diagnosis.
    Perched groundwater is reported as the uppermost wet layer, not merged
    with any deeper water table. This result must not replace the API head.
    """
    if not np.isfinite(dry_thickness_m) or dry_thickness_m < 0:
        raise ValueError("Dry thickness must be finite and nonnegative")
    h = layer_heads(heads, layers)
    wet = saturated_thickness(h, layers) > dry_thickness_m
    any_wet = wet.any(axis=0)
    index = np.argmax(wet, axis=0)
    columns = np.arange(h.shape[1])
    pressure = np.where(any_wet, h[index, columns], np.nan)
    confined = any_wet & (pressure > layers["layer_tops"][index, columns])
    water_table = np.where(any_wet & ~confined, pressure, np.nan)
    return dict(layer_0based=np.where(any_wet, index, -1),
                uppermost_saturated_head_m=pressure, water_table_m=water_table,
                uppermost_wet_layer_confined=confined,
                top_layer_dry=~wet[0], saturated_thickness_m=saturated_thickness(h, layers))


def completion_layer_candidates(well_top_m, well_depth_m, layer_tops, botm, cell):
    """Layers intersecting total well completion; not a screened-layer assignment.

    Return all candidates because total depth alone cannot identify a screen
    or justify a transmissivity-weighted observation across multiple layers.
    """
    if not np.isfinite(well_top_m) or not np.isfinite(well_depth_m) or well_depth_m <= 0:
        raise ValueError("Completion requires finite well-top elevation and positive depth")
    bottom = well_top_m - well_depth_m
    overlap = np.minimum(layer_tops[:, cell], well_top_m) - np.maximum(botm[:, cell], bottom)
    return dict(well_bottom_m=float(bottom),
                candidate_layers_0based=np.flatnonzero(overlap > 0).tolist(),
                completion_below_model_m=float(max(botm[-1, cell] - bottom, 0)),
                screen_assignment="Unknown: total well depth does not identify the screened interval")
