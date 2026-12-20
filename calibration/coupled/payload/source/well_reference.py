"""Geometry-only well operator with an unchanged point reference across meshes."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data/published_model_inputs/input/Complex/Complex.mesh'


def original_geometry():
    lines = SOURCE.read_text().splitlines()
    n = int(lines[0].split()[-1])
    return dict(tri=np.loadtxt(io.StringIO('\n'.join(lines[2:2+n])), dtype=int)[:, 1:4]-1,
                nodes=np.loadtxt(io.StringIO('\n'.join(lines[n+4:]))))


def well_coordinates():
    """Assume WGS84 source coordinates; use the explicit official NOAA grid."""
    grid = ROOT / 'data/geodesy/us_noaa_conus.tif'
    if not grid.exists():
        raise FileNotFoundError(grid)
    transform = Transformer.from_pipeline(
        '+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad '
        f'+step +inv +proj=hgridshift +grids={grid} '
        '+step +proj=utm +zone=18 +ellps=clrk66')
    wells = pd.read_csv(ROOT / 'data/processed/well_metadata.csv')
    wells['x_m'], wells['y_m'] = transform.transform(wells.longitude, wells.latitude)
    return wells


def locate(point, g):
    """Choose the containing polygon, with lowest index for an exact shared edge."""
    cells = [i for i, vertices in enumerate(g['tri'])
             if Polygon(g['nodes'][vertices, 1:3]).covers(point)]
    if not cells:
        raise ValueError(f'Well coordinate {point} lies outside the model mesh')
    return min(cells), len(cells)


def well_observation_support(g, original=None, coordinates=None):
    """Map heads to wells while keeping the original terrain plane fixed.

    Point terrain and reported well top are separate diagnostic depth references.
    Neither establishes a common surveyed datum; centered errors are primary.
    No neighboring-cell search uses groundwater observations or model fit.
    """
    original = original_geometry() if original is None else original
    coordinates = well_coordinates() if coordinates is None else coordinates
    rows = []
    for well in coordinates.itertuples():
        point = Point(well.x_m, well.y_m)
        source_cell, source_count = locate(point, original)
        cell, count = locate(point, g)
        nodes = original['nodes'][original['tri'][source_cell]]
        # Center before solving to avoid ill-conditioning at UTM magnitudes.
        xy = nodes[:, 1:3]-nodes[0, 1:3]
        weights = np.linalg.solve(np.vstack([xy.T, np.ones(3)]),
                                  np.r_[np.array([point.x, point.y])-nodes[0, 1:3], 1.])
        if not np.all(np.isfinite(weights)) or np.any(weights < -1e-8):
            raise ValueError(f'Invalid interpolation weights for {well.well}')
        rows.append(dict(well=well.well, x_m=point.x, y_m=point.y,
                         cell_1based=cell+1, head_index_0based=cell,
                         source_cell_1based=source_cell+1,
                         point_surface_m=float(weights @ nodes[:, 4]),
                         reported_well_top_m=float(well.well_top_elevation_m),
                         cell_surface_m=float(g['nodes'][g['tri'][cell], 4].mean()),
                         containing_cells_count=count, source_containing_cells_count=source_count))
    return pd.DataFrame(rows)
