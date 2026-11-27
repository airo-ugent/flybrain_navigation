"""pSPL's reference length under PI decision 21 (docs/04 1.8, docs/05) and the planner's grid search: the
shortest free-space path on the room's floor plan from the start pose to the edge of the goal region (a disc
of navigation.GOAL_M about the room's goal), and progress as the share of that reference closed. A smoke,
not a result: every number from it stays a smoke until the registration note is filed.

The floor plan is the room's walls, partitions and fixed furniture as axis-aligned rectangles (the
``floor_rects`` of a room and of its stored streams; docs/04 1.4 and docs/05 5.2: clutter and people are
obstacles, not floor plan) and optional circles. A point is free when its clearance to every shape is at
least the footprint radius (the bumper outline's circumscribed radius) [design: stand-in for Nav2's
inflation]. Distances: a point whose straight segment to the region edge is free takes that segment's length
(exact); otherwise Dijkstra on an occupancy grid of CELL_M cells whose moves go up to REACH cells in any
direction with every crossed cell free, the region entered at its edge; round tests/unit/test_free_space.py's
partition the grid path runs 0.47% longer than the exact any-angle path. A point inside the inflation (in
contact, or closer than the radius) is joined to the nearest free cells by a straight segment. ``Field.path``
traces that same shortest path, so flybrain/teacher/planner.py's route and this reference are one search on
one grid, one floor plan and one radius. With no floor plan, or no free path from the start, the straight
line to the region edge is the stated approximation (decision 21).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from flybrain.metrics.navigation import GOAL_M

CELL_M = 0.025  # [design] grid resolution
REACH = 5  # [design] longest grid move, in cells


@dataclass(frozen=True)
class FloorPlan:
    rects: np.ndarray  # (R, 4) cx, cy, sx, sy
    circles: np.ndarray  # (C, 3) x, y, r
    radius: float  # inflation: the footprint radius

    def clearance(self, pts) -> np.ndarray:
        """Distance of points (N, 2) to the nearest shape (inf with none; 0 inside one)."""
        p = np.asarray(pts, dtype=float).reshape(-1, 2)
        d = np.full(len(p), np.inf)
        if len(self.rects):
            r = self.rects
            gx = np.maximum(np.abs(p[:, None, 0] - r[:, 0]) - r[:, 2] / 2, 0.0)
            gy = np.maximum(np.abs(p[:, None, 1] - r[:, 1]) - r[:, 3] / 2, 0.0)
            d = np.minimum(d, np.hypot(gx, gy).min(1))
        if len(self.circles):
            c = self.circles
            gap = np.hypot(p[:, None, 0] - c[:, 0], p[:, None, 1] - c[:, 1]) - c[:, 2]
            d = np.minimum(d, np.maximum(gap, 0.0).min(1))
        return d

    def free(self, pts) -> np.ndarray:
        return self.clearance(pts) >= self.radius

    def segment_free(self, a, b) -> bool:
        """Every point of the segment a-b free (sampled at a quarter cell)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, math.ceil(np.hypot(*(b - a)) / (CELL_M / 4)) + 1)
        return bool(self.free(a + np.linspace(0, 1, n)[:, None] * (b - a)).all())


def plan_of(floor_rects, outline) -> FloorPlan:
    """The floor plan of rectangles (cx, cy, sx, sy), inflated by the circumscribed radius of ``outline``."""
    radius = float(np.hypot(*np.asarray(outline, float).reshape(-1, 2).T).max())
    return FloorPlan(np.asarray(floor_rects, float).reshape(-1, 4), np.zeros((0, 3)), radius)


def from_streams(z) -> FloorPlan | None:
    """The floor plan stored with a closed-loop episode (closed_loop_batch.save: floor_rects and the bumper
    outline; the stored clutter is not floor plan), or None when the streams carry none."""
    return plan_of(z["floor_rects"], z["outline"]) if "floor_rects" in z and "outline" in z else None


def load_plan(streams: Path) -> FloorPlan | None:
    """from_streams of a streams.npz."""
    with np.load(streams) as f:
        return from_streams(f)


def _moves() -> list[tuple[int, int]]:
    """Grid moves of up to REACH cells, one per direction, half of them (the graph is undirected)."""
    return [(dx, dy) for dx in range(0, REACH + 1) for dy in range(-REACH, REACH + 1)
            if math.gcd(dx, dy) == 1 and (dx > 0 or dy > 0)]  # fmt: skip


def _shift(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """b[y, x] = a[y + dy, x + dx], False outside the grid."""
    ny, nx = a.shape
    b = np.zeros_like(a)
    b[max(0, -dy) : ny - max(0, dy), max(0, -dx) : nx - max(0, dx)] = a[
        max(0, dy) : ny - max(0, -dy), max(0, dx) : nx - max(0, -dx)
    ]
    return b


class Field:
    """Free-space distance to the edge of the goal region (a disc of ``region`` about ``goal``) from any
    point of the grid's extent: the floor plan's shapes, the region and ``points``, plus REACH cells."""

    def __init__(self, plan: FloorPlan, goal, region: float = GOAL_M, points=()):
        self.plan, self.goal, self.region = plan, np.asarray(goal, float)[:2], region
        pts = [self.goal - region, self.goal + region, *np.asarray(points, float).reshape(-1, 2)]
        for x, y, sx, sy in plan.rects:
            pts += [(x - sx / 2, y - sy / 2), (x + sx / 2, y + sy / 2)]
        for x, y, r in plan.circles:
            pts += [(x - r, y - r), (x + r, y + r)]
        lo, hi = np.min(pts, 0) - REACH * CELL_M, np.max(pts, 0) + REACH * CELL_M
        self.lo = lo
        nx, ny = (np.ceil((hi - lo) / CELL_M).astype(int) + 1).tolist()
        xs, ys = lo[0] + CELL_M * np.arange(nx), lo[1] + CELL_M * np.arange(ny)
        self.centres = np.stack(np.meshgrid(xs, ys), -1)  # (ny, nx, 2)
        free = plan.free(self.centres.reshape(-1, 2)).reshape(ny, nx)
        src, dst, w = [], [], []
        for dx, dy in _moves():
            m = max(abs(dx), abs(dy))
            crossed = {(round(s * dx), round(s * dy)) for s in np.linspace(0, 1, 4 * m + 1)}
            ok = free.copy()
            for cx, cy in crossed:
                ok &= _shift(free, cx, cy)
            i = np.flatnonzero(ok)
            src.append(i)
            dst.append(i + dy * nx + dx)
            w.append(np.full(len(i), math.hypot(dx, dy) * CELL_M))
        d_goal = np.hypot(*(self.centres - self.goal).transpose(2, 0, 1)).ravel()
        entry = np.flatnonzero(free.ravel() & (d_goal <= region + CELL_M))  # the region entered at its edge
        n = nx * ny  # node n: the region
        src.append(np.full(len(entry), n))
        dst.append(entry)
        w.append(np.maximum(d_goal[entry] - region, 1e-12))  # explicit zeros would be no edge
        g = coo_matrix((np.concatenate(w), (np.concatenate(src), np.concatenate(dst))), shape=(n + 1, n + 1))
        dist, self.pred = dijkstra(g.tocsr(), directed=False, indices=n, return_predecessors=True)
        self.dist = dist[:n].reshape(ny, nx)

    def edge(self, p) -> np.ndarray:
        """The point of the region's edge on the ray from the goal through p."""
        return self.goal + (p - self.goal) * self.region / float(np.hypot(*(p - self.goal)))

    def _join(self, p) -> tuple[float, int | None]:
        """(free-space distance from p to the region edge, the flat index of the grid cell p joins, or None
        for the straight segment to the edge): (0, None) inside the region, (inf, None) when cut off."""
        d = float(np.hypot(*(p - self.goal)))
        if d <= self.region:
            return 0.0, None
        if self.plan.segment_free(p, self.edge(p)):
            return d - self.region, None
        ix, iy = np.round((p - self.lo) / CELL_M).astype(int)
        ny, nx = self.dist.shape
        rows = np.arange(max(0, iy - REACH), min(ny, iy + REACH + 1))
        cols = np.arange(max(0, ix - REACH), min(nx, ix + REACH + 1))
        flat = (rows[:, None] * nx + cols[None]).ravel()
        c, dc = self.centres.reshape(-1, 2)[flat], self.dist.ravel()[flat]
        total = np.hypot(*(c - p).T) + dc
        inside = not self.plan.free(p[None])[0]  # in the inflation: join the nearest free cells straight
        for k in np.argsort(total):
            if not np.isfinite(total[k]):
                break
            if inside or self.plan.segment_free(p, c[k]):
                return float(total[k]), int(flat[k])
        return math.inf, None

    def __call__(self, p) -> float:
        """Shortest free-space distance from point p to the region edge (0 inside; inf when cut off)."""
        return self._join(np.asarray(p, float)[:2])[0]

    def path(self, p) -> np.ndarray | None:
        """That shortest path (N, 2), its polyline length self(p): p, the cells down Dijkstra's predecessors,
        and the edge point beyond the last cell unless that cell lies in the region; [p] inside the region,
        None when cut off."""
        p = np.asarray(p, float)[:2]
        d, k = self._join(p)
        if not math.isfinite(d):
            return None
        if k is None:
            return p[None] if d == 0 else np.array([p, self.edge(p)])
        cells, region = [k], self.dist.size  # node dist.size is the region
        while self.pred[cells[-1]] != region:
            cells.append(int(self.pred[cells[-1]]))
        pts = [p, *self.centres.reshape(-1, 2)[cells]]
        if np.hypot(*(pts[-1] - self.goal)) > self.region:
            pts.append(self.edge(pts[-1]))
        return np.array(pts)


def reference(plan: FloorPlan | None, start, goal, region: float = GOAL_M) -> float:
    """Decision 21's reference: the free-space distance from start to the region edge, the length of the
    planner's path to it (Field.path, flybrain/teacher/planner.py); with no floor plan, or no free path, the
    straight line to the region edge (the stated approximation)."""
    start = np.asarray(start, float)[:2]  # a pose (x, y, yaw) or a point
    straight = max(0.0, float(np.hypot(*(start - np.asarray(goal, float)[:2]))) - region)
    if plan is None:
        return straight
    r = Field(plan, goal, region, [start])(start)
    return r if math.isfinite(r) else straight


def progress(plan: FloorPlan | None, xy, goal, region: float = GOAL_M) -> tuple[float, np.ndarray, str]:
    """(reference, per-step progress, what the reference is) for poses xy (T, 2) from xy[0]: progress is the
    reference less the remaining free-space distance to the region edge, clipped to [0, reference]."""
    xy, goal = np.asarray(xy, float)[:, :2], np.asarray(goal, float)[:2]
    kind = "straight line (no floor plan)"
    if plan is not None:
        f = Field(plan, goal, region, xy)
        remain = np.array([f(p) for p in xy])
        kind = "free space" if math.isfinite(remain[0]) else "straight line (start cut off)"
    if kind != "free space":
        remain = np.maximum(np.hypot(*(xy - goal).T) - region, 0.0)
    ref = float(remain[0])
    return ref, np.clip(ref - remain, 0.0, ref), kind
