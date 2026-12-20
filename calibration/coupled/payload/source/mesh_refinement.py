"""Conforming, geometry-only local refinement of the published triangular mesh."""
from collections import defaultdict

import numpy as np
import pandas as pd
from pyproj import Transformer


def _edge(a, b):
    return tuple(sorted((int(a), int(b))))


def _edges(triangle):
    a, b, c = triangle
    return (_edge(a, b), _edge(b, c), _edge(c, a))


def _children(triangle, midpoints, nodes):
    """Split a clockwise triangle on marked edges without hanging nodes."""
    a, b, c = map(int, triangle)
    marks = [e in midpoints for e in _edges(triangle)]
    count = sum(marks)
    if count == 0:
        return [(a, b, c)]
    if count == 3:
        m, n, p = [midpoints[e] for e in _edges(triangle)]
        return [(a, m, p), (m, b, n), (p, n, c), (m, n, p)]
    # Rotate only: all resulting triangles retain the source orientation.
    if count == 1:
        while _edge(a, b) not in midpoints:
            a, b, c = b, c, a
        m = midpoints[_edge(a, b)]
        return [(a, m, c), (m, b, c)]
    while not (_edge(a, b) in midpoints and _edge(b, c) in midpoints):
        a, b, c = b, c, a
    m, n = midpoints[_edge(a, b)], midpoints[_edge(b, c)]
    # The shorter of the two valid quadrilateral diagonals avoids needless slivers.
    if np.linalg.norm(nodes[a][1:3] - nodes[n][1:3]) <= np.linalg.norm(nodes[m][1:3] - nodes[c][1:3]):
        return [(m, b, n), (a, m, n), (a, n, c)]
    return [(m, b, n), (a, m, c), (m, n, c)]


def _geometry(nodes, triangles, parent, original):
    triangles = np.asarray(triangles, dtype=int)
    nodes = np.asarray(nodes, dtype=float)
    xy = nodes[triangles, 1:3]
    u, v = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    signed = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    if not np.all(np.isfinite(signed) & (signed < 0)):
        raise ValueError("Refinement requires nondegenerate clockwise source triangles")
    centers = xy.mean(axis=1)
    lon, lat = Transformer.from_crs(26718, 4326, always_xy=True).transform(*centers.T)
    result = dict(original)
    result.update(n=len(triangles), tri=triangles, nodes=nodes, centers=centers,
                  lon=np.asarray(lon), lat=np.asarray(lat), area=-signed / 2,
                  top=nodes[triangles, 4].mean(axis=1),
                  bottom=nodes[triangles, 3].mean(axis=1),
                  soils=original["soils"].iloc[parent].reset_index(drop=True).copy(),
                  att=original["att"].iloc[parent].reset_index(drop=True).copy(),
                  source_parent=np.asarray(parent, dtype=int))
    # Preserve the source cell attribute INDEX; source_parent is the explicit map.
    return result


def _river_rows(rivers, midpoint, child_triangles, old_parent):
    edge_cells = defaultdict(list)
    for cell, triangle in enumerate(child_triangles):
        for edge in _edges(triangle):
            edge_cells[edge].append(cell)
    records, descendants = [], {}
    for row in rivers.to_dict("records"):
        a, b = int(row["FROM"]) - 1, int(row["TO"]) - 1
        mid = midpoint.get(_edge(a, b))
        chain = [a, b] if mid is None else [a, mid, b]
        ids = []
        for start, end in zip(chain[:-1], chain[1:]):
            child = dict(row)
            child.update(INDEX=len(records) + 1, FROM=start + 1, TO=end + 1)
            for side in ("LEFT", "RIGHT"):
                old_cell = int(row[side]) - 1
                matches = [c for c in edge_cells[_edge(start, end)] if old_parent[c] == old_cell]
                if len(matches) != 1:
                    raise ValueError(f"River {row['INDEX']} {side} must touch exactly one child triangle")
                child[side] = matches[0] + 1
            records.append(child)
            ids.append(child["INDEX"])
        descendants[int(row["INDEX"])] = ids
    by_id = {row["INDEX"]: row for row in records}
    for row in rivers.to_dict("records"):
        ids = descendants[int(row["INDEX"])]
        for i, ident in enumerate(ids):
            child = by_id[ident]
            downstream = int(row["DOWN"])
            child["DOWN"] = ids[i + 1] if i + 1 < len(ids) else (
                descendants[downstream][0] if downstream > 0 else downstream)
            for key in ("UP1", "UP2"):
                upstream = int(row[key])
                child[key] = descendants[upstream][-1] if upstream > 0 else upstream
            if i > 0:
                child["UP1"], child["UP2"] = ids[i - 1], -1
    return pd.DataFrame(records, columns=rivers.columns)


def _check_conservation(original, refined, rivers, refined_rivers):
    parent = refined["source_parent"]
    area = np.bincount(parent, weights=refined["area"], minlength=original["n"])
    volume = np.bincount(parent, weights=refined["area"] * (refined["top"] - refined["bottom"]),
                         minlength=original["n"])
    np.testing.assert_allclose(area, original["area"], rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(volume, original["area"] * (original["top"] - original["bottom"]),
                               rtol=1e-9, atol=1e-6)
    # For inherited K, porosity, Ss and Sy, integrated storage capacity is preserved.
    for key in ("KSATH", "KSATV", "MAXSMC", "MINSMC"):
        np.testing.assert_array_equal(refined["soils"][key], original["soils"].iloc[parent][key])
    lengths = {}
    for mesh, table in ((original, rivers), (refined, refined_rivers)):
        xy = mesh["nodes"][table[["FROM", "TO"]].to_numpy(int) - 1, 1:3]
        values = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1)
        lengths[id(mesh)] = pd.Series(values).groupby(table.SOURCE_REACH.to_numpy()).sum()
    np.testing.assert_allclose(lengths[id(refined)], lengths[id(original)], rtol=1e-10, atol=1e-8)
    # Bed K, width and thickness are unchanged within every source reach, so C sums too.
    for key in ("SHAPE", "MATL", "BC", "RES"):
        attributes = rivers.set_index("SOURCE_REACH")[key]
        np.testing.assert_array_equal(refined_rivers[key], attributes.loc[refined_rivers.SOURCE_REACH])


def refine_geometry(g, riv, reach_ids=(9, 10, 11), levels=2):
    """Return shared VIC/MF6 geometry and source-preserving refined river records.

    Cell/source_parent arrays are zero-based; source river node/cell IDs remain
    one-based. New node elevations interpolate source planes. Each round marks
    every edge of triangles touching the chosen source reaches; neighbors use
    conforming transition triangles. No observed water levels enter selection.
    This helper starts from the source mesh, not an already-refined geometry.
    """
    if not isinstance(levels, int) or isinstance(levels, bool) or levels < 0:
        raise ValueError("levels must be a nonnegative integer")
    if "source_parent" in g:
        raise ValueError("Pass the original geometry and specify all refinement levels")
    rivers = riv.copy(deep=True)
    if rivers.INDEX.duplicated().any() or not set(reach_ids).issubset(set(rivers.INDEX)):
        raise ValueError("Source reach IDs must be unique and selected IDs must exist")
    rivers["SOURCE_REACH"] = rivers.INDEX
    original_rivers = rivers.copy(deep=True)
    parent = np.arange(g["n"], dtype=int)
    current = _geometry(g["nodes"].copy(), g["tri"].copy(), parent, g)
    for _ in range(levels):
        selected = rivers.loc[rivers.SOURCE_REACH.isin(reach_ids)]
        cells = set(selected[["LEFT", "RIGHT"]].to_numpy(int).ravel() - 1)
        marked = set(edge for cell in cells for edge in _edges(current["tri"][cell]))
        nodes = list(current["nodes"].copy())
        midpoint = {}
        for a, b in sorted(marked):
            midpoint[(a, b)] = len(nodes)
            node = (nodes[a] + nodes[b]) / 2
            node[0] = len(nodes) + 1
            nodes.append(node)
        triangles, old_parent = [], []
        for cell, triangle in enumerate(current["tri"]):
            children = _children(triangle, midpoint, nodes)
            triangles.extend(children)
            old_parent.extend([cell] * len(children))
        old_parent = np.asarray(old_parent, dtype=int)
        rivers = _river_rows(rivers, midpoint, triangles, old_parent)
        parent = parent[old_parent]
        current = _geometry(nodes, triangles, parent, g)
    _check_conservation(g, current, original_rivers, rivers)
    current["refinement"] = dict(reach_ids=list(reach_ids), levels=levels,
                                  original_cells=g["n"], refined_cells=current["n"])
    return current, rivers


def plot_refinement(original, refined, rivers, path):
    """Save an input-comparison figure around source reaches 9-11 (no observations)."""
    from matplotlib import pyplot as plt
    from matplotlib.collections import PolyCollection

    source_nodes = [3, 4, 139, 62]  # Source nodes 4, 5, 140, 63.
    xy = original["nodes"][source_nodes, 1:3]
    origin = original["nodes"][4, 1:3]
    lower, upper = xy.min(axis=0) - 20, xy.max(axis=0) + 20
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for ax, mesh, label in zip(axes, (original, refined), ("Source mesh", "Local refinement")):
        ax.add_collection(PolyCollection(mesh["nodes"][mesh["tri"], 1:3] - origin,
                                          facecolors="#f2f1eb", edgecolors=".55", linewidths=.45))
        # Refined channel nodes are interpolated on the same original geometry.
        for row in rivers.itertuples():
            line = refined["nodes"][[row.FROM - 1, row.TO - 1], 1:3] - origin
            ax.plot(*line.T, color="#2166ac", lw=1.4)
        ax.plot(0, 0, "o", color="black", ms=4)
        ax.annotate("Node 5", (0, 0), xytext=(5, 7), textcoords="offset points", fontsize=9)
        ax.set(xlim=(lower[0] - origin[0], upper[0] - origin[0]),
               ylim=(lower[1] - origin[1], upper[1] - origin[1]), aspect="equal",
               title=f"{label}: {mesh['n']} cells")
        ax.set_axis_off()
        x, y = lower - origin + 5
        ax.plot([x, x + 10], [y, y], color="black", lw=1.3)
        ax.text(x + 5, y + 2, "10 m", ha="center", fontsize=8)
    fig.supxlabel("Geometry-only test: source channel path, bed profiles and material properties retained.", fontsize=9)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
