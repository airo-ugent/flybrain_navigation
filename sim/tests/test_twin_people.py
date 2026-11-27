"""Unit tests for the people, the route and carrot, L0 and the command delay (simulator-free)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from flybrain.readout.goal import goal_features
from sim.scenes import people as pp
from sim.scenes import route
from sim.sensors import range as rng
from sim.tasks import safety
from sim.tasks.commands import CONTROL_PERIOD_S, CommandDelay
from sim.tests.test_twin_scene import path as script_path

T = np.arange(0.0, 60.0, 0.1)


def test_person_walks_back_and_forth_with_dwell():
    p = pp.Person("p", ((0.0, 0.0), (2.0, 0.0)), 1.0, 0.0, 1.0, (1.0, 0.0, 1.0))
    np.testing.assert_allclose(pp.pose(p, 1.0), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(pp.pose(p, 2.5)[:2], [2.0, 0.0])  # standing at the end
    np.testing.assert_allclose(pp.pose(p, 4.0), [1.0, 0.0, math.pi])  # walking back
    np.testing.assert_allclose(pp.pose(p, 6.0)[:2], [0.0, 0.0])  # one cycle: 2 + 1 + 2 + 1 s


def test_people_speeds_and_section_radius():
    assert all(0.8 <= p.speed <= 1.5 for p in pp.PEOPLE)
    assert pp.scan_radius(0.197) == pytest.approx(math.sqrt(0.25**2 - 0.053**2))
    assert pp.scan_radius(1.0) == pp.PED_R


def test_people_keep_clear_of_robot_each_other_and_room():
    robot = script_path()[::5]  # 0.1 s steps
    static = safety.obstacles()
    xy = np.array([pp.poses(t)[:, :2] for t in T])  # (T, P, 2)
    gaps = [safety.clearance(r, xy[k], pp.PED_R, static)[1] for k, r in enumerate(robot)]
    assert min(gaps) >= 0.25
    for i, j in itertools.combinations(range(len(pp.PEOPLE)), 2):
        assert np.hypot(*(xy[:, i] - xy[:, j]).T).min() >= 0.7
    polys, circles = static
    axes = xy.reshape(-1, 2)
    for q in polys:
        assert safety.point_distance(axes, q).min() >= 0.35
    for x, y, r in circles:
        assert np.hypot(axes[:, 0] - x, axes[:, 1] - y).min() - r >= 0.35


def test_route_keeps_off_the_walls():
    pts = route.path()
    radius = math.hypot(*safety.FOOTPRINT) / 2
    polys, _ = safety.obstacles()
    for wall in polys[:4]:  # room.walls() come first: the floor plan
        assert safety.point_distance(pts, wall).min() >= radius
    assert np.hypot(*np.diff(pts, axis=0).T).max() <= route.STEP_M + 1e-9


def test_carrot_ahead_capped_and_arrival_only_at_the_end():
    c = route.Carrot(route.path())
    xy, phi, d, s, arrived = c.step(np.array([-2.5, -0.8, 0.0]))
    assert s == 0.0 and not arrived and 2.4 < d <= route.CARROT_M  # along the path, past a bend
    progress = [c.step(p)[3] for p in script_path()]
    assert (np.diff(progress) >= 0).all()
    xy, phi, d, s, arrived = c.step(np.array([*route.WAYPOINTS[-1], 1.0]))
    assert arrived and np.allclose(xy, route.WAYPOINTS[-1]) and phi == pytest.approx(-1.0)


def test_goal_features_match_the_readout():
    phi, d = np.array([0.3, -2.0, 3.0]), np.array([1.0, 2.5, 4.0])
    ours = np.array([route.goal_features(a, b) for a, b in zip(phi, d, strict=True)])
    np.testing.assert_allclose(ours, goal_features(phi, d))


def test_polygon_geometry():
    sq = safety.OUTLINE
    assert safety.inside(np.array([[0.0, 0.0], [1.0, 0.0]]), sq).tolist() == [True, False]
    np.testing.assert_allclose(safety.point_distance(np.array([[1.0, 0.0]]), sq), [1.0 - safety.HX])
    shifted = sq + np.array([safety.FOOTPRINT[0] + 0.2, 0.0])
    assert safety.polygon_distance(sq, shifted) == pytest.approx(0.2)
    assert safety.polygon_distance(sq, sq + np.array([0.5, 0.0])) == 0.0
    thin = safety._box((0.0, 0.0), (0.1, 2.0))  # crosses the outline with no vertex inside either
    assert not safety.inside(thin, sq).any() and not safety.inside(sq, thin).any()
    assert safety.polygon_distance(sq, thin) == 0.0


def test_contact_and_clearance():
    far = np.array([[0.0, 0.0]])  # robot well away from the people below
    pose = np.array([0.0, -0.16, 0.0])
    _, d_people = safety.clearance(pose, np.array([[1.0, -0.16]]), 0.25)
    assert d_people == pytest.approx(1.0 - safety.HX - 0.25)
    _, d_people = safety.clearance(pose, np.array([[0.5, -0.16]]), 0.25)
    assert d_people == 0.0  # contact
    d_static, _ = safety.clearance(np.array([3.5, 0.0, 0.0]), far + 9.0, 0.25)
    assert d_static == pytest.approx(4.0 - 3.5 - safety.HX)


def test_field_events_and_scan_hits():
    scan = np.full((2, rng.N_LIDAR), np.inf)
    az = rng.lidar_azimuth()
    j = int(np.argmin(np.abs(az[0])))  # S01 ray straight ahead
    scan[0, j] = 2.0
    pts = rng.hits(scan)
    np.testing.assert_allclose(
        pts, [[rng.LIDARS["S01"][0][0] + 2.0 * math.cos(az[0, j]), 0.2175 + 2.0 * math.sin(az[0, j])]]
    )
    assert safety.field_events(pts) == {"protective": True, "warning": True}
    assert safety.field_events(pts + np.array([1.5, 0.0])) == {"protective": False, "warning": True}
    assert safety.field_events(np.zeros((0, 2))) == {"protective": False, "warning": False}


def test_command_delay():
    d = CommandDelay(0.04)
    assert d.arrived(0.0) is None
    for k in range(5):
        d.send(k * CONTROL_PERIOD_S, k)
    assert d.arrived(0.035) is None
    assert d.arrived(0.04) == 0 and d.arrived(0.065) == 1 and d.arrived(0.08) == 2
    z = CommandDelay(0.0)
    z.send(0.0, "a")
    assert z.arrived(0.0) == "a"
