"""pSPL's reference under PI decision 21 (flybrain/metrics/free_space.py) on synthetic floor plans: a smoke
until the registration note is filed."""

import itertools
import math

import numpy as np
import pytest

from flybrain.metrics import free_space as fs
from flybrain.metrics import navigation as nav
from flybrain.teacher import planner

R = 0.48  # about the bumper outline's circumscribed radius
ROOM = np.array([[0, 3.05, 8, 0.1], [0, -3.05, 8, 0.1], [4.05, 0, 0.1, 6.2], [-4.05, 0, 0.1, 6.2]])
NONE = np.zeros((0, 3))


def detour() -> float:
    """Exact shortest path from (-2, -1) to the 0.5 m region about (2, -1) round a 0.1 m partition up to
    y = 1, inflated by R: a tangent to the corner circle, its arc, the 0.1 m top, the mirror image, less
    the region radius (the last leg points at the goal)."""
    d = math.hypot(1.95, 2.0)  # start to the corner circle's centre (-0.05, 1)
    toward = math.atan2(-2.0, -1.95) % (2 * math.pi)
    touch = (toward - math.acos(R / d)) % (2 * math.pi)  # the tangent point, upper-left side
    arc = R * (touch - math.pi / 2)
    return 2 * (math.sqrt(d * d - R * R) + arc) + 0.1 - nav.GOAL_M


def test_open_room_reference_is_the_straight_line_less_the_region():
    plan = fs.FloorPlan(ROOM, NONE, R)
    for start, goal in (((-3, 0), (3, 0)), ((-3, -2), (3, 2)), ((-2, 0.3), (1, -1.7))):
        straight = math.dist(start, goal) - nav.GOAL_M
        assert fs.reference(plan, start, goal) == pytest.approx(straight, abs=1e-9)
        assert fs.reference(None, start, goal) == pytest.approx(straight, abs=1e-9)  # no floor plan
    empty = fs.FloorPlan(np.zeros((0, 4)), NONE, R)  # no obstacles at all
    assert fs.reference(empty, (0, 0), (3, 4)) == pytest.approx(4.5)
    assert fs.reference(empty, (0, 0), (0.3, 0)) == 0.0  # the start inside the region


def test_goal_behind_a_wall_is_further_than_the_straight_line():
    plan = fs.FloorPlan(np.vstack([ROOM, [[0, -1, 0.1, 4]]]), NONE, R)  # from the south wall up to y = 1
    ref = fs.reference(plan, (-2, -1), (2, -1))
    assert ref > 4.0 - nav.GOAL_M + 2.0  # the straight line (3.5 m) runs through the partition
    assert ref == pytest.approx(detour(), rel=0.006)  # the grid's excess on this detour: under 0.6%
    assert ref >= detour()  # here longer: the cells keep the radius at their centres
    blocked = fs.FloorPlan(np.vstack([ROOM, [[0, 0, 0.1, 6]]]), NONE, R)  # no way round
    assert fs.reference(blocked, (-2, -1), (2, -1)) == pytest.approx(3.5)  # the straight line stands in


def test_planner_path_has_the_reference_length():
    """The planner's route (flybrain/teacher/planner.py) and decision 21's reference are one search: round a
    wall between start and goal, the route's length to the region edge is the scorer's reference."""
    plan = fs.FloorPlan(np.vstack([ROOM, [[0, -1, 0.1, 4]]]), NONE, R)  # from the south wall up to y = 1
    start, goal = np.array([-2.0, -1.0]), np.array([2.0, -1.0])
    pts = planner.path(plan, start, goal)
    assert np.array_equal(pts[0], start) and np.array_equal(pts[-1], goal)
    assert math.dist(pts[-2], goal) == pytest.approx(nav.GOAL_M)  # the region's edge, then the goal
    ref = fs.reference(plan, start, goal)
    assert nav.path_length(pts[:-1]) == pytest.approx(ref, abs=1e-9) and ref > 4.0 - nav.GOAL_M + 2.0
    assert fs.progress(plan, np.array([start, goal]), goal)[0] == pytest.approx(ref, abs=1e-9)  # the scorer's
    assert all(plan.segment_free(a, b) for a, b in itertools.pairwise(pts[:-1]))  # clear of the wall
    straight = planner.path(fs.FloorPlan(ROOM, NONE, R), (-3, 0), (3, 0))  # in clear sight: one segment
    np.testing.assert_allclose(straight, [[-3, 0], [2.5, 0], [3, 0]])
    with pytest.raises(ValueError, match="no free path"):  # no way round: the planner refuses
        planner.path(fs.FloorPlan(np.vstack([ROOM, [[0, 0, 0.1, 6]]]), NONE, R), start, goal)


def test_progress_is_the_share_of_the_reference_closed():
    plan = fs.FloorPlan(ROOM, np.array([[0.0, 2.0, 0.2]]), R)
    xy = np.c_[np.linspace(-3, 2.6, 57), np.zeros(57)]
    ref, prog, kind = fs.progress(plan, xy, (3, 0))
    assert kind == "free space" and ref == pytest.approx(5.5)
    assert prog[0] == 0 and prog[-1] == pytest.approx(ref)  # in the region: all of it, no snap needed
    assert np.allclose(prog, np.clip(xy[:, 0] + 3, 0, ref))
    away = fs.progress(plan, xy[::-1][7:], (3, 0))  # from 1.9 m out, moving away: clipped at 0
    assert away[0] == pytest.approx(0.6) and (away[1] == 0).all()
    assert fs.progress(None, xy, (3, 0))[2] == "straight line (no floor plan)"


def test_from_streams_reads_the_stored_floor_plan():
    outline = np.array([[0.3635, 0.316], [-0.3635, 0.316], [-0.3635, -0.316], [0.3635, -0.316]])
    clutter = np.array([[1, 1, 0.4, 0.6, 1], [-1, 1, 0.2, 0.2, 0]])  # a box, a cylinder: obstacles
    z = {"floor_rects": ROOM, "clutter": clutter, "outline": outline}
    plan = fs.from_streams(z)
    assert plan.radius == pytest.approx(math.hypot(0.727, 0.632) / 2)
    assert np.array_equal(plan.rects, ROOM) and plan.circles.shape == (0, 3)  # clutter is not floor plan
    assert fs.from_streams({"floor_rects": ROOM}) is None
    assert plan.clearance([[0, 2.5]]) == pytest.approx([0.5])


def test_score_with_a_reference():
    n = 11
    z = {"t": np.arange(n) * 0.02, "odom_pose": np.c_[np.linspace(0, 1, n), np.zeros((n, 2))],
         "route": np.c_[np.linspace(0, 10, 101), np.zeros(101)], "progress": np.linspace(0, 1, n),
         "contact": np.zeros(n, bool), "l0_protective": np.zeros(n, bool), "l0_warning": np.zeros(n, bool),
         "clearance_static": np.ones(n), "clearance_people": np.ones(n), "u_goal": np.ones((n, 2)),
         "readout": np.zeros((n, 2))}  # fmt: skip
    s = nav.score(z, (2.0, np.linspace(0, 1, n)))
    assert s["reference_m"] == 2.0 and s["route_m"] == pytest.approx(10.0)
    assert s["pspl"] == pytest.approx(0.5) and s["progress_frac"] == pytest.approx(0.5)
    assert "reference_m" not in nav.score(z)
    assert math.isnan(nav.score(z, (0.0, np.zeros(n)))["pspl"])  # start inside the region: undefined
