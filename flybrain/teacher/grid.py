"""Lidar-plane occupancy on a map-frame grid (docs/04 section 1.5, docs/05 section 6.4).

A static floor-plan layer (walls, doors, fixed furniture) plus the hits of both nanoScan3 scans within
5 m, each hit's cell kept occupied for MEMORY_S after it was last seen (``Memory``), so a narrow passage does
not open and close with the robot's yaw; the teacher reads the clearance field (metres to the nearest
occupied cell). Cell (iy, ix) covers x in origin_x + [ix, ix + 1) res, likewise y.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt

RES = 0.05  # m [design]
SCAN_RANGE = 5.0  # m, the teacher's view (docs/04 section 1.5)
MEMORY_S = 1.0  # s [design]: a scan hit's cell stays occupied this long after it was last seen


class Grid(NamedTuple):
    occ: np.ndarray  # (ny, nx) bool
    origin: tuple[float, float]  # map coordinates of the corner of cell (0, 0)
    res: float


def floor_plan(rects, bounds, res: float = RES) -> Grid:
    """Grid over bounds (x0, y0, x1, y1) with the cells whose centre lies in a rectangle (cx, cy, sx, sy)."""
    x0, y0, x1, y1 = bounds
    xc = x0 + (np.arange(math.ceil((x1 - x0) / res)) + 0.5) * res
    yc = y0 + (np.arange(math.ceil((y1 - y0) / res)) + 0.5) * res
    occ = np.zeros((len(yc), len(xc)), bool)
    for cx, cy, sx, sy in rects:
        occ |= (np.abs(yc[:, None] - cy) <= sy / 2) & (np.abs(xc[None] - cx) <= sx / 2)
    return Grid(occ, (x0, y0), res)


def cells(grid: Grid, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(iy, ix, inside) of map points (..., 2); indices clipped into the grid."""
    ix = np.floor((xy[..., 0] - grid.origin[0]) / grid.res).astype(int)
    iy = np.floor((xy[..., 1] - grid.origin[1]) / grid.res).astype(int)
    ny, nx = grid.occ.shape
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1), inside


def clearance(grid: Grid) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest occupied cell centre."""
    return distance_transform_edt(~grid.occ) * grid.res


def lookup(field: np.ndarray, grid: Grid, xy: np.ndarray) -> np.ndarray:
    """Field value at map points (nearest cell); 0 outside the grid (outside counts as occupied)."""
    iy, ix, inside = cells(grid, xy)
    return np.where(inside, field[iy, ix], 0.0)


def scan_points(ranges: np.ndarray, azimuth: np.ndarray, origins: np.ndarray) -> np.ndarray:
    """base_link hits (N, 2) of the scanners (ranges and azimuths (S, R), origins (S, 2)) within 5 m."""
    p = origins[:, None] + ranges[..., None] * np.stack([np.cos(azimuth), np.sin(azimuth)], -1)
    p = p.reshape(-1, 2)
    return p[np.isfinite(p).all(1) & (np.hypot(*p.T) <= SCAN_RANGE)]


def to_map(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """base_link points (N, 2) into the map frame at pose (x, y, yaw)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points @ np.array([[c, s], [-s, c]]) + pose[:2]


def off_plan(floor: Grid, floor_clear: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Mask of map points inside the grid and farther than 1.5 cells from a floor-plan obstacle.

    Hits on walls and fixed furniture belong to the floor plan, so both chains see the same walls and a
    scene without clutter gives the floor plan itself.
    """
    iy, ix, inside = cells(floor, points)
    return inside & (floor_clear[iy, ix] > 1.5 * floor.res)


def off_people(points: np.ndarray, people: np.ndarray, r: float) -> np.ndarray:
    """Mask of map points (N, 2) farther than r from every person's current position (rows x, y, ...):
    the teacher meets people through its social cost on their states, not as occupancy."""
    return (np.hypot(*(points[:, None] - people[None, :, :2]).transpose(2, 0, 1)) > r).all(1)


class Memory:
    """The floor plan plus the off-plan map-frame scan hits it is given (clutter and people in the scan plane)
    of the last MEMORY_S: a cell hit at step j stays occupied through step j + MEMORY_S / dt."""

    def __init__(self, floor: Grid, floor_clear: np.ndarray, dt: float):
        self.floor, self.floor_clear, self.keep = floor, floor_clear, round(MEMORY_S / dt)
        self.seen = np.full(floor.occ.shape, -1 - self.keep)  # the step each cell was last hit (never)

    def grid(self, points: np.ndarray, k: int) -> Grid:
        """The grid at step k, given that step's map-frame hits (N, 2)."""
        iy, ix, _ = cells(self.floor, points[off_plan(self.floor, self.floor_clear, points)])
        self.seen[iy, ix] = k
        return Grid(self.floor.occ | (self.seen >= k - self.keep), self.floor.origin, self.floor.res)
