"""The planner route of a room and its carrot (sim/scenes/route.py, simulator-free): a smoke until the
registration note is filed."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from flybrain.metrics import free_space as fs
from flybrain.metrics import navigation as nav
from sim.scenes import route
from sim.tasks import safety

# a 10 x 7 m room, a partition from the north wall down to y = -1 at x = 0, start west and goal east of it
RECTS = np.array([[5.05, 0, 0.1, 7.2], [-5.05, 0, 0.1, 7.2], [0, 3.55, 10, 0.1], [0, -3.55, 10, 0.1],
                  [0, 1.25, 0.1, 4.5]])  # fmt: skip
ROOM = SimpleNamespace(floor_rects=lambda: RECTS, start=(-3.0, 2.0, 0.0), goal=(3.0, 2.0))


def test_route_is_the_planner_path_round_the_partition():
    pts = route.of_room(ROOM)
    plan = route.floor_plan(ROOM)
    assert plan.radius == pytest.approx(float(np.hypot(*safety.OUTLINE.T).max()))  # the stored outline's
    assert np.array_equal(pts[0], ROOM.start[:2]) and np.array_equal(pts[-1], ROOM.goal)
    assert np.hypot(*np.diff(pts, axis=0).T).max() <= route.STEP_M + 1e-9
    assert pts[:, 1].min() < -1.0 - plan.radius + 0.05  # round the partition's end, not through it
    assert plan.clearance(pts).min() >= plan.radius - 0.01  # the footprint keeps off the floor plan
    edge = int(np.argmax(np.hypot(*(pts - ROOM.goal).T) <= nav.GOAL_M + 1e-9))  # first point on the region
    stored = fs.from_streams({"floor_rects": RECTS, "outline": safety.OUTLINE})  # what the scorer reads
    ref = fs.reference(stored, ROOM.start, ROOM.goal)
    assert nav.path_length(pts[: edge + 1]) == pytest.approx(ref, abs=1e-6) and ref > 6.0 - nav.GOAL_M + 2.0


def test_carrot_runs_along_the_route_to_the_goal():
    pts = route.of_room(ROOM)
    c = route.Carrot(pts)
    _, _, d, s, arrived = c.step(np.array([*ROOM.start[:2], 0.0]))
    assert s == 0.0 and not arrived and d == pytest.approx(route.CARROT_M, abs=route.STEP_M)
    progress = [c.step(np.array([*p, 0.0]))[3] for p in pts[::10]]
    assert (np.diff(progress) >= 0).all()
    xy, _, _, _, arrived = c.step(np.array([*ROOM.goal, 0.0]))
    assert arrived and np.array_equal(xy, ROOM.goal)  # the goal when closer than 2.5 m
