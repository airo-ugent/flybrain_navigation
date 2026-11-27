"""Global planner on the floor plan and the carrot 2.5 m ahead (docs/05 section 5.2). A smoke, not a
result, until the registration note is filed.

``path``: the route of a room (sim/scenes/route.py), the shortest path from the start to the goal on the
room's floor plan, by flybrain/metrics/free_space.py's search (one grid, one inflation radius, one
floor-plan input with pSPL's decision-21 reference, whose length is this path's up to the goal region's
edge) [design: stand-in for the frozen SmacPlanner2D configuration of docs/05 5.2].

``cost_to_go``, ``route`` and ``carrot``: the older 8-connected search on a teacher grid.Grid, replanned from
every pose. Only flybrain/teacher/labels.py reads them, for streams that carry no carrot of their own (the
twin's streams carry the route's carrot); kept so the stored open-loop labels reproduce.

``field`` and ``at``: the teacher's local cost-to-go (flybrain/teacher/mppi.py's progress term), a weighted
8-connected Dijkstra to the carrot on the teacher's own grid within its 5 m view.
"""

from __future__ import annotations

import heapq
import math
from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from flybrain.metrics import free_space as fs
from flybrain.teacher.grid import SCAN_RANGE, Grid, cells

LOOKAHEAD = 2.5  # m [design]
STEPS = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def cost_to_go(grid: Grid, free: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Shortest 8-connected path length (m) from every free cell to the goal's cell; inf if unreachable."""
    ny, nx = free.shape
    dist = np.full(free.shape, np.inf)
    iy, ix, _ = cells(grid, np.asarray(goal, float))
    dist[iy, ix] = 0.0
    heap = [(0.0, int(iy), int(ix))]
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dy, dx, c in STEPS:
            v, u = y + dy, x + dx
            if 0 <= v < ny and 0 <= u < nx and free[v, u] and d + c * grid.res < dist[v, u]:
                dist[v, u] = d + c * grid.res
                heapq.heappush(heap, (dist[v, u], v, u))
    return dist


def centre(grid: Grid, iy: int, ix: int) -> np.ndarray:
    """Map coordinates of a cell centre."""
    return np.array(grid.origin) + (np.array([ix, iy]) + 0.5) * grid.res


def route(grid: Grid, ctg: np.ndarray, xy: np.ndarray, length: float = np.inf) -> np.ndarray:
    """Map points (N, 2) from xy down the cost-to-go to the goal cell, stopping after ``length`` metres.

    A start outside the reachable cells joins at the nearest reachable cell.
    """
    ny, nx = ctg.shape
    y, x, _ = cells(grid, np.asarray(xy, float))
    if not np.isfinite(ctg[y, x]):
        ry, rx = np.nonzero(np.isfinite(ctg))
        j = np.argmin((ry - y) ** 2 + (rx - x) ** 2)
        y, x = ry[j], rx[j]
    pts = [np.asarray(xy, float), centre(grid, y, x)]
    arc = 0.0
    while ctg[y, x] > 0 and arc < length:
        y, x = min(
            ((y + dy, x + dx) for dy, dx, _ in STEPS if 0 <= y + dy < ny and 0 <= x + dx < nx),
            key=lambda c: ctg[c] + math.dist(c, (y, x)) * grid.res,
        )
        pts.append(centre(grid, y, x))
        arc += np.hypot(*(pts[-1] - pts[-2]))
    return np.array(pts)


def carrot(grid: Grid, ctg: np.ndarray, xy, goal) -> np.ndarray:
    """The point LOOKAHEAD metres along the route from xy, or the goal when the route is shorter."""
    pts = route(grid, ctg, xy, LOOKAHEAD)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    if arc[-1] < LOOKAHEAD:
        return np.asarray(goal, float)
    return np.array([np.interp(LOOKAHEAD, arc, pts[:, i]) for i in (0, 1)])


def path(plan: fs.FloorPlan, start, goal) -> np.ndarray:
    """Shortest path (N, 2) from start to goal on the floor plan: free_space.Field's path to the edge of the
    navigation.GOAL_M region, then straight to the goal. ValueError when no free path reaches the region."""
    start, goal = np.asarray(start, float)[:2], np.asarray(goal, float)[:2]
    pts = fs.Field(plan, goal, points=[start]).path(start)
    if pts is None:
        raise ValueError(f"no free path from {start.tolist()} to the goal region at {goal.tolist()}")
    return np.vstack([pts, goal])


class Field(NamedTuple):
    ctg: np.ndarray  # (ny, nx) cost-to-go of the window's cells
    origin: tuple[float, float]  # map coordinates of the corner of window cell (0, 0)
    res: float
    sealed: bool  # no way from the centre to the goal within the window through cells lighter than block


def field(grid: Grid, weight: np.ndarray, goal, centre, block: float) -> Field:
    """Cost-to-go to ``goal`` on the square window of ``grid`` within SCAN_RANGE of ``centre``.

    8-connected Dijkstra; a move costs its length times the mean weight of its two cells (``weight``, over
    the whole grid; inf blocks a cell). The source is the goal's cell, or the unblocked cell nearest the
    goal. Cells the search does not reach take the nearest reached cell's value plus the distance to it, so
    every value is finite. ``sealed``: no window cell is lighter than ``block``, or the lighter cells nearest
    ``centre`` and nearest the goal lie in different 8-connected components of them (the teacher passes
    W_BLOCK: a way only through occupancy, a standing person's band or cells where a footprint disc would
    overlap occupancy is sealed; the centre's own cell may be one of those).
    """
    c = np.asarray(centre, float)[:2]
    iy, ix, _ = cells(grid, np.array([c - SCAN_RANGE, c + SCAN_RANGE]))
    w = weight[iy[0] : iy[1] + 1, ix[0] : ix[1] + 1]
    origin = (grid.origin[0] + ix[0] * grid.res, grid.origin[1] + iy[0] * grid.res)
    ny, nx = w.shape
    free = np.isfinite(w)
    if not free.any():
        return Field(np.zeros(w.shape), origin, grid.res, True)
    xy = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), -1) * grid.res + np.array(origin) + grid.res / 2
    near = np.where(free, np.hypot(*(xy - np.asarray(goal, float)[:2]).transpose(2, 0, 1)), np.inf)
    idx = np.arange(ny * nx).reshape(ny, nx)
    wf = w.ravel()
    src, dst, cost = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idx[: ny - dy, max(0, -dx) : nx - max(0, dx)].ravel()
        b = idx[dy:, max(0, dx) : nx - max(0, -dx)].ravel()
        m = math.hypot(dy, dx) * grid.res * (wf[a] + wf[b]) / 2
        ok = np.isfinite(m)
        src.append(a[ok])
        dst.append(b[ok])
        cost.append(m[ok])
    g = coo_matrix((np.concatenate(cost), (np.concatenate(src), np.concatenate(dst))), shape=(ny * nx,) * 2)
    ctg = dijkstra(g.tocsr(), directed=False, indices=int(np.argmin(near))).reshape(ny, nx)
    reached = np.isfinite(ctg)
    if not reached.all():
        d, (jy, jx) = distance_transform_edt(~reached, return_indices=True)
        ctg = ctg[jy, jx] + d * grid.res
    return Field(ctg, origin, grid.res, sealed(w < block, xy, c, np.asarray(goal, float)[:2]))


def sealed(light: np.ndarray, xy: np.ndarray, centre: np.ndarray, goal: np.ndarray) -> bool:
    """Whether the cells of ``light`` (cell centres xy) nearest centre and nearest goal are disconnected."""
    ly, lx = np.nonzero(light)
    if not len(ly):
        return True
    a, b = (np.argmin(np.hypot(*(xy[ly, lx] - q).T)) for q in (centre, goal))
    lab = label(light, np.ones((3, 3)))[0]
    return bool(lab[ly[a], lx[a]] != lab[ly[b], lx[b]])


def at(f: Field, xy: np.ndarray) -> np.ndarray:
    """Field values at map points (..., 2): the cell's value inside the window; outside it, the nearest
    edge cell's value plus the straight-line remainder to the point."""
    ny, nx = f.ctg.shape
    q = np.floor((xy - np.array(f.origin)) / f.res).astype(int)
    jx, jy = np.clip(q[..., 0], 0, nx - 1), np.clip(q[..., 1], 0, ny - 1)
    edge = np.array(f.origin) + (np.stack([jx, jy], -1) + 0.5) * f.res
    out = (jx != q[..., 0]) | (jy != q[..., 1])
    return f.ctg[jy, jx] + np.where(out, np.hypot(*np.moveaxis(xy - edge, -1, 0)), 0.0)
