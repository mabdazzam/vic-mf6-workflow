"""Conservative dry-channel transmission of VIC runoff, through the existing API.

This is a shallow-film, zero-travel-time approximation. It accounts for runoff
infiltration before the outlet, not a replacement for a dynamic channel model.
Native groundwater DRN discharge remains unchanged. No seasonal switch or
observation-dependent correction is used.
"""
from collections import defaultdict, deque
import heapq

import numpy as np
import pandas as pd


def channel_catchments(g, rivers):
    """Priority-flood the triangle adjacency from channel cells using terrain only."""
    edges = defaultdict(list)
    for cell, tri in enumerate(g['tri']):
        for a, b in zip(tri, np.roll(tri, -1)):
            edges[tuple(sorted((int(a), int(b))))].append(cell)
    neighbors = [[] for _ in range(g['n'])]
    for cells in edges.values():
        if len(cells) > 2: raise ValueError('Nonmanifold mesh')
        if len(cells) == 2:
            a, b = cells; neighbors[a].append(b); neighbors[b].append(a)
    labels = np.full(g['n'], -1, dtype=int)
    parent = np.full(g['n'], -1, dtype=int)
    filled = np.asarray(g['top']).copy()
    queue = []
    for r, row in enumerate(rivers.itertuples()):
        for cell in (row.LEFT-1, row.RIGHT-1):
            if labels[cell] < 0:
                labels[cell] = r; heapq.heappush(queue, (filled[cell], cell))
    while queue:
        elevation, cell = heapq.heappop(queue)
        for other in sorted(neighbors[cell]):
            if labels[other] >= 0: continue
            parent[other] = cell; labels[other] = labels[cell]
            filled[other] = max(elevation, filled[other])
            heapq.heappush(queue, (filled[other], other))
    if np.any(labels < 0): raise ValueError('Every runoff cell must reach a source channel')
    return labels, parent, filled


class RunoffDelivery:
    def __init__(self, g, rivers, connections, sy, work):
        self.g = g
        self.labels, parent, filled = channel_catchments(g, rivers)
        ids = {int(v): i for i, v in enumerate(rivers.INDEX)}
        self.down = np.array([ids[int(v)] if v > 0 else -1 for v in rivers.DOWN])
        indegree = np.bincount(self.down[self.down >= 0], minlength=len(rivers))
        queue = deque(np.flatnonzero(indegree == 0)); self.order = []
        while queue:
            r = int(queue.popleft()); self.order.append(r)
            target = self.down[r]
            if target >= 0:
                indegree[target] -= 1
                if indegree[target] == 0: queue.append(target)
        if len(self.order) != len(rivers): raise ValueError('River network contains a cycle')
        self.cells = []; self.beds = []; self.capacity = []; self.thickness = []
        for row in rivers.itertuples():
            c = connections[connections.reach.eq(row.INDEX)]
            assert len(c) == 2
            self.cells.append(c.cell.to_numpy(int)-1)
            self.beds.append(c.elevation_m.to_numpy(float))
            self.capacity.append(c.bed_conductance_m2_day.to_numpy(float))
            self.thickness.append(.11 if row.MATL == 1 else 1.)
        self.cells = np.array(self.cells); self.beds = np.array(self.beds)
        self.capacity = np.array(self.capacity); self.thickness = np.array(self.thickness)
        self.sy = np.broadcast_to(np.asarray(sy), (g['n'],))
        pd.DataFrame(dict(cell=np.arange(1,g['n']+1),reach=rivers.INDEX.to_numpy()[self.labels],
            downstream_cell=np.where(parent < 0, 0, parent+1),fill_depth_m=filled-g['top'])).to_csv(work/'runoff_catchments.csv',index=False)

    def route(self, runoff_m3, heads, dt_days):
        runoff = np.asarray(runoff_m3, dtype=float)
        heads = np.asarray(heads, dtype=float)
        if runoff.shape != (self.g['n'],) or heads.shape != runoff.shape:
            raise ValueError('Runoff/head shapes must match cells')
        if not np.isfinite(dt_days) or dt_days <= 0 or not np.isfinite(runoff).all() or not np.isfinite(heads).all() or np.any(runoff < -1e-10):
            raise ValueError('Invalid runoff, heads or duration')
        runoff = np.maximum(runoff, 0.)
        volumes = np.bincount(self.labels, weights=runoff, minlength=len(self.down))
        infiltration = np.zeros_like(runoff); outlet = 0.
        for r in self.order:
            cells = self.cells[r]; beds = self.beds[r]
            # Neglect surface-film pressure; cap disconnected leakage at a unit
            # gradient. No downward transfer where groundwater is at/above bed.
            potential = self.capacity[r] * np.clip(beds-heads[cells], 0., self.thickness[r]) * dt_days
            # Only fill an existing upper-layer deficit; reserve half its Sy
            # capacity and subtract transfers already assigned to shared cells.
            ceiling = np.minimum(beds, self.g['interface'][cells])
            deficit = np.maximum(ceiling-np.maximum(heads[cells],self.g['bottom'][cells]),0.)
            room = np.maximum(.5*self.sy[cells]*self.g['area'][cells]*deficit-infiltration[cells],0.)
            potential = np.minimum(potential, room)
            total = float(potential.sum())
            losses = potential * min(1., volumes[r]/total) if total > 0 else potential
            np.add.at(infiltration, cells, losses)
            remaining = max(0., float(volumes[r]-losses.sum()))
            if self.down[r] < 0: outlet += remaining
            else: volumes[self.down[r]] += remaining
        np.testing.assert_allclose(outlet+infiltration.sum(),runoff.sum(),rtol=1e-12,atol=1e-8)
        return outlet, infiltration
