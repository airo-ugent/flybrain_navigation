"""L0 as a logger (docs/05 section 6.7): field events from the scans, contact against the bumper outline.

numpy only. Per control step: a protective-field and a warning-field event when any lidar hit of
either scanner lies inside the field polygon (base_link, union of both scanners [design]); the
clearance between the bumper outline and every obstacle (walls, clutter, people) from the ground-truth
geometry, contact when it reaches zero (collisions are off in the twin, so contact is geometric).
docs/05: a breach or a contact ends the episode as a failure; this episode ends on contact and records
the first breach as the failure time [design: so the 60 s recording stays whole under the placeholder
field]. L0 never brakes the robot.

FIELDS is a registered **placeholder** field set: no fitted field set has been read (docs/02 section 8).
Protective: 3.0 m ahead of the front bumper (the nanoScan3's protective-field range, docs/02 section 1),
0.1 m wider than the outline each side; warning: 1.0 m further and 0.3 m wider each side. Field
switching by speed band and travel direction (lateral, backward) is not modelled.
"""

from __future__ import annotations

import math

import numpy as np

FOOTPRINT = (0.727, 0.632)  # m over the bumper plates (docs/02); centred on base_link [verify]
HX, HY = FOOTPRINT[0] / 2, FOOTPRINT[1] / 2


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Counter-clockwise rectangle x0..x1, y0..y1 (4 x 2)."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


OUTLINE = _rect(-HX, -HY, HX, HY)  # bumper outline in base_link
FIELDS = {
    "protective": _rect(HX, -(HY + 0.1), HX + 3.0, HY + 0.1),  # [placeholder]
    "warning": _rect(HX, -(HY + 0.4), HX + 4.0, HY + 0.4),  # [placeholder]
}


def inside(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Which points (N x 2) lie inside the convex counter-clockwise polygon."""
    a, b = poly, np.roll(poly, -1, axis=0)
    e, r = b - a, points[:, None, :] - a[None]
    return ((e[None, :, 0] * r[..., 1] - e[None, :, 1] * r[..., 0]) >= 0).all(axis=1)


def to_world(poly: np.ndarray, pose) -> np.ndarray:
    """Polygon in base_link placed at planar pose (x, y, yaw)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return poly @ np.array([[c, s], [-s, c]]) + np.asarray(pose[:2])


def _point_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of points p (N x 2) to segment ab."""
    d = b - a
    f = np.clip(((p - a) @ d) / (d @ d), 0.0, 1.0)
    return np.hypot(*(p - a - f[:, None] * d).T)


def point_distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Signed distance of points to a convex polygon (negative inside)."""
    d = np.min(
        [_point_segment(points, a, b) for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True)], axis=0
    )
    return np.where(inside(points, poly), -d, d)


def _edges_cross(p: np.ndarray, q: np.ndarray) -> bool:
    """Whether an edge of polygon p properly crosses an edge of polygon q."""
    a, b = p[:, None], np.roll(p, -1, axis=0)[:, None]
    c, d = q[None], np.roll(q, -1, axis=0)[None]

    def side(u, v, w):  # cross product (v - u) x (w - u)
        (du, dv), (eu, ev) = (v - u).T, (w - u).T
        return du * ev - dv * eu

    return bool(((side(a, b, c) * side(a, b, d) < 0) & (side(c, d, a) * side(c, d, b) < 0)).any())


def polygon_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Distance between two convex polygons; 0 when they touch or overlap."""
    if inside(p, q).any() or inside(q, p).any() or _edges_cross(p, q):
        return 0.0
    return float(min(point_distance(p, q).min(), point_distance(q, p).min()))


def obstacles(walls=None, clutter=None) -> tuple[list[np.ndarray], np.ndarray]:
    """Static obstacles (default: the room's) as polygons (walls, boxes) and circles (x, y, r) (cylinders).

    ``walls`` as (centre, size) pairs, ``clutter`` as (kind, x, y, size, height, rgb) rows (as room.py).
    """
    from sim.scenes import room

    walls = room.walls() if walls is None else walls
    polys = [_box(c[:2], s[:2]) for c, s in walls]
    circles = []
    for kind, x, y, size, _, _ in room.CLUTTER if clutter is None else clutter:
        if kind == "box":
            polys.append(_box((x, y), size))
        else:
            circles.append((x, y, size[0]))
    return polys, np.array(circles).reshape(-1, 3)


def _box(centre, size) -> np.ndarray:
    """Axis-aligned rectangle of the given size about centre."""
    (x, y), (sx, sy) = centre, size
    return _rect(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2)


def clearance(pose, people_xy: np.ndarray, people_r: float, static=None) -> tuple[float, float]:
    """(static, people) clearance (m) of the bumper outline at pose; 0 means contact."""
    polys, circles = static or obstacles()
    out = to_world(OUTLINE, pose)
    d_static = min(polygon_distance(out, q) for q in polys)
    if len(circles):
        d_static = min(d_static, float((point_distance(circles[:, :2], out) - circles[:, 2]).min()))
    d_people = float((point_distance(np.asarray(people_xy), out) - people_r).min())
    return max(d_static, 0.0), max(d_people, 0.0)


def field_events(points: np.ndarray) -> dict[str, bool]:
    """Per field, whether any lidar hit (base_link, N x 2) lies inside it."""
    return {name: bool(inside(points, poly).any()) for name, poly in FIELDS.items()}
