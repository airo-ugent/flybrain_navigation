"""The route of a room and its carrot (docs/05 section 5.2). A smoke, not a result, until the registration
note is filed.

The route is flybrain/teacher/planner.py's shortest path on the room's floor plan (its walls, partitions and
fixed furniture, ``Variant.floor_rects``; clutter and people are obstacles, not floor plan) from the drawn
start to the drawn goal, inflated by the bumper outline's circumscribed radius: the search of pSPL's
decision-21 reference (flybrain/metrics/free_space.py), so the route's length up to the edge of the goal
region (the navigation.GOAL_M disc at the goal) is that reference [design: stand-in for the frozen Nav2
SmacPlanner2D]. ``path`` makes any polyline dense (at STEP_M for the carrot).

WAYPOINTS, the scripted loop of the one-room runner, stays only for sim/tasks/t1_episode.py and the default
room of sim/tasks/closed_loop.py (and their records); the batch runners' scripted-drive routes
(sim/tasks/rl_env.route_of) go through ``path`` too; T1 rooms take ``of_room``.

Carrot: progress is the path point nearest the base, searched forward only, within PROGRESS_WINDOW_M of
the last progress; the carrot lies CARROT_M further along the path, or is the goal (the path's end) when
closer. Goal features f_c = (sin phi_c, cos phi_c, min(d_c, 2.5 m)) with phi_c and d_c in base_link, as
flybrain.readout.goal.goal_features (checked in sim/tests). They are recorded for the teacher, u_goal and
the baselines, never fed to a core.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from flybrain.metrics import free_space as fs
from flybrain.teacher import planner
from sim.tasks import safety

WAYPOINTS = ((-2.5, -0.8), (-1.3, -0.16), (2.85, -0.16), (-1.4, -0.16), (-2.75, -0.85))  # the loop [design]
CARROT_M = 2.5  # docs/05 section 5.2 [design]
D_CAP_M = 2.5  # distance cap of f_c
ARRIVAL_M = 0.3  # docs/05 section 5.2: the carrot's own arrived flag (rl_env's termination, t1_episode)
# only; closed-loop episodes end at flybrain.metrics.navigation.GOAL_M (0.5 m, docs/04 1.8) of the goal
STEP_M = 0.02  # path resolution
PROGRESS_WINDOW_M = 1.0  # [design] forward search per control step


def floor_plan(v) -> fs.FloorPlan:
    """The floor plan of a room (sim/scenes/variants.Variant): its floor_rects, inflated by the footprint."""
    return fs.plan_of(v.floor_rects(), safety.OUTLINE)


def of_room(v) -> np.ndarray:
    """The route of a room: the planner's path from v.start to v.goal on its floor plan, dense."""
    return path(planner.path(floor_plan(v), v.start, v.goal))


def path(waypoints=WAYPOINTS, step: float = STEP_M) -> np.ndarray:
    """Dense path (N x 2) through the waypoints, corners included, about ``step`` apart."""
    pts = [np.asarray(waypoints[0], dtype=float)[None]]
    for a, b in itertools.pairwise(waypoints):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(1, math.ceil(np.hypot(*(b - a)) / step))
        pts.append(a + np.linspace(0, 1, n + 1)[1:, None] * (b - a))
    return np.concatenate(pts)


class Carrot:
    """Progress along the path and the carrot, one control step at a time."""

    def __init__(self, pts: np.ndarray):
        self.pts = pts
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        self.i = 0

    def step(self, pose) -> tuple[np.ndarray, float, float, float, bool]:
        """(carrot xy, phi_c, d_c, progress s, arrived) at planar pose (x, y, yaw)."""
        ahead = np.flatnonzero((self.s >= self.s[self.i]) & (self.s <= self.s[self.i] + PROGRESS_WINDOW_M))
        self.i = int(ahead[np.argmin(np.hypot(*(self.pts[ahead] - pose[:2]).T))])
        j = min(int(np.searchsorted(self.s, self.s[self.i] + CARROT_M)), len(self.pts) - 1)
        rel = self.pts[j] - pose[:2]
        phi = math.remainder(math.atan2(rel[1], rel[0]) - pose[2], 2 * math.pi)
        arrived = j == len(self.pts) - 1 and float(np.hypot(*rel)) <= ARRIVAL_M
        return self.pts[j], phi, float(np.hypot(*rel)), float(self.s[self.i]), arrived


def goal_features(phi: float, d: float) -> np.ndarray:
    """f_c = (sin phi_c, cos phi_c, min(d_c, 2.5 m))."""
    return np.array([math.sin(phi), math.cos(phi), min(d, D_CAP_M)])
