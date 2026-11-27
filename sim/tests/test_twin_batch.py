"""Unit tests for the batched twin's simulator-free parts: GPU base, room variants, conditions, model scan."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sim.randomisation import conditions, textures
from sim.scenes import people as pp
from sim.scenes import route
from sim.scenes import variants as V
from sim.sensors import range as rng
from sim.tasks import gpu_base as gb
from sim.tasks import safety
from sim.tasks.commands import ideal_path
from sim.tests.test_twin_scene import SWERVE
from sim.tests.test_twin_scene import path as script_path
from sim.twin_import import swerve as sw

ROOMS = [V.draw(i, 100 + i, 10100 + i, "nominal", 30.0) for i in range(6)]


def test_gpu_base_matches_the_swerve_model():
    g = np.random.default_rng(0)
    twist = np.vstack([g.normal(0, 0.3, (20, 3)), [[0.0, 0.0, 0.0], [-0.3, 0.0, 0.0]]])
    now = g.uniform(-2 * math.pi, 2 * math.pi, (len(twist), 4))  # the joint's reported range, edge included
    base = gb.Base(SWERVE.xy, SWERVE.wheel_radius, "cpu")
    steer, rate = base.inverse(torch.tensor(twist), torch.tensor(now))
    want = [SWERVE.inverse(t, s) for t, s in zip(twist, now, strict=True)]
    np.testing.assert_allclose(steer.numpy(), [w[0] for w in want], atol=1e-12)
    np.testing.assert_allclose(rate.numpy(), [w[1] for w in want], atol=1e-12)
    fk = base.forward(steer, rate).numpy()
    np.testing.assert_allclose(fk, [SWERVE.forward(*w) for w in want], atol=1e-12)
    pose = g.normal(0, 1, (len(twist), 3))
    moved = gb.integrate(torch.tensor(pose), torch.tensor(twist), 0.005).numpy()
    np.testing.assert_allclose(
        moved, [sw.integrate(p, t, 0.005) for p, t in zip(pose, twist, strict=True)], atol=1e-12
    )


def test_numpy_and_torch_steer_rules_agree_on_a_grid():
    """swerve.steer_rule in numpy and in torch: equal to rounding (atan2 differs by an ulp between the two)
    on readings across [-2 pi, 2 pi], the edge and the wrap included, and twists with stopped, slow and fast
    modules."""
    vals = [-0.3, -5e-5, 0.0, 5e-5, 0.3]
    twist = np.array([(vx, vy, w) for vx in vals for vy in vals for w in (-0.5, 0.0, 0.5)])
    base = gb.Base(SWERVE.xy, SWERVE.wheel_radius, "cpu")
    for r in np.linspace(-2 * math.pi, 2 * math.pi, 49):
        now = np.full((len(twist), 4), r)
        steer, rate = base.inverse(torch.tensor(twist), torch.tensor(now))
        want = [SWERVE.inverse(t, s) for t, s in zip(twist, now, strict=True)]
        np.testing.assert_allclose(steer.numpy(), [w[0] for w in want], rtol=0, atol=1e-12)
        np.testing.assert_allclose(rate.numpy(), [w[1] for w in want], rtol=0, atol=1e-12)


def test_root_pose_and_velocity():
    pose = torch.tensor([[1.0, 2.0, 2.5], [0.0, 0.0, -3.0]], dtype=torch.float64)
    root = gb.root_pose(pose, torch.tensor([[10.0, 0.0, 0.0], [0.0, 15.0, 0.0]], dtype=torch.float64))
    np.testing.assert_allclose(root[:, :3].numpy(), [[11.0, 2.0, 0.0], [0.0, 15.0, 0.0]])
    np.testing.assert_allclose(gb.yaw(root[:, 3:]).numpy(), [2.5, -3.0], atol=1e-12)
    vel = gb.root_velocity(pose, torch.tensor([[0.3, 0.1, 0.2], [0.0, 0.0, 0.0]], dtype=torch.float64))
    c, s = math.cos(2.5), math.sin(2.5)
    np.testing.assert_allclose(
        vel[0].numpy(), [0.3 * c - 0.1 * s, 0.3 * s + 0.1 * c, 0, 0, 0, 0.2], atol=1e-12
    )


def test_ideal_path_is_the_scripted_path():
    from sim.scenes import room

    np.testing.assert_allclose(ideal_path(room.START)[1:], script_path()[:-1], atol=1e-12)


def test_rooms_are_drawn_from_their_seeds():
    again = V.draw(2, 102, 10102, "nominal", 30.0)
    assert again.record() == ROOMS[2].record()
    assert len({(v.layout, len(v.clutter), round(v.jitter, 6)) for v in ROOMS}) == len(ROOMS)
    for v in ROOMS:
        assert V.N_CLUTTER[0] <= len(v.clutter) <= V.CLUTTER_SLOTS and len(v.people) <= V.PEOPLE_SLOTS
        assert len(v.walls) <= V.WALL_SLOTS and V.JITTER[0] <= v.jitter <= V.JITTER[1]
        assert all(V.SPEED[0] <= p.speed <= V.SPEED[1] for p in v.people)
        assert all(h > rng.LIDARS["S01"][0][2] for *_, h, _ in v.clutter)


@pytest.mark.parametrize("layout", list(V.LAYOUTS))
@pytest.mark.parametrize("jitter", V.JITTER)
def test_every_layout_holds_the_drive(layout, jitter):
    lx, _ = V.LAYOUTS[layout][0]
    path = ideal_path((-lx / 2 + V.START[0], V.START[1], 0.0), jitter, 30.0)[::5]
    static = safety.obstacles(V.walls(layout), ())
    assert min(safety.clearance(p, np.array([[1e3, 1e3]]), 0.0, static)[0] for p in path) >= 0.3


@pytest.mark.parametrize("v", ROOMS, ids=lambda v: v.layout)
def test_clutter_and_people_keep_clear(v):
    path = ideal_path(v.start, v.jitter, 30.0)
    polys, circles = safety.obstacles([], v.clutter)
    t = np.arange(0.0, 30.0, 0.1)
    xy = np.array([[pp.pose(p, s)[:2] for p in v.people] for s in t]).reshape(len(t), -1, 2)
    for k, p in enumerate(path[::5]):
        out = safety.to_world(safety.OUTLINE, p)
        assert all(safety.polygon_distance(out, q) >= V.CLEAR_M for q in polys)
        assert (safety.point_distance(circles[:, :2], out) - circles[:, 2] >= V.CLEAR_M).all()
        assert (safety.point_distance(xy[k], out) - pp.PED_R >= 0.25).all()
    static = safety.obstacles(v.walls, v.clutter)
    for i in range(len(v.people)):
        assert V.static_gap(xy[:, i], static) >= pp.PED_R + 0.1
        for j in range(i):
            assert np.hypot(*(xy[:, i] - xy[:, j]).T).min() >= 0.7


def test_conditions_change_only_what_they_name():
    nominal = ROOMS[0]
    dim = V.draw(0, 100, 10100, "T4.7-dim-warm", 30.0)
    held = V.draw(0, 100, 10100, "T4.8-heldout-textures", 30.0)
    assert (dim.clutter, dim.people, dim.walls) == (nominal.clutter, nominal.people, nominal.walls)
    a, b = nominal.appearance, dim.appearance
    assert a["floor"] == b["floor"] and a["wall"] == b["wall"]
    c = conditions.CONDITIONS["T4.7-dim-warm"]
    assert c.intensity[0] <= b["intensity"] <= c.intensity[1] < conditions.NOMINAL.intensity[0]
    assert c.kelvin[1] < conditions.NOMINAL.kelvin[0] <= a["kelvin"]
    assert held.appearance["floor"]["texture"] in textures.names("heldout")
    assert held.appearance["intensity"] == a["intensity"]


def test_texture_sets():
    train, held = textures.names("train"), textures.names("heldout")
    assert train and held and not set(train) & set(held)
    for name in textures.SPEC:
        im = textures.image(name)
        assert im.shape == (textures.SIZE, textures.SIZE) and 0.0 <= im.min() <= im.max() <= 1.0
        assert im.std() > 0.01


def test_model_scan():
    rects = np.array([[5.05, 0.0, 0.1, 10.0]])  # a wall whose face is at x = 5
    scan = rng.model_scan(np.zeros(3), rects, np.zeros((0, 3)))
    az = rng.lidar_azimuth()
    j = int(np.argmin(np.abs(az[0])))  # S01 ray straight ahead
    assert scan[0, j] == pytest.approx((5.0 - rng.LIDARS["S01"][0][0]) / math.cos(az[0, j]))
    circle = np.array([[3.0, rng.LIDARS["S01"][0][1], 0.5]])  # ahead of S01, on its straight-ahead ray
    scan = rng.model_scan(np.zeros(3), np.zeros((0, 4)), circle)
    assert az[0, j] == pytest.approx(0.0, abs=1e-12)
    assert scan[0, j] == pytest.approx(3.0 - rng.LIDARS["S01"][0][0] - 0.5)
    assert np.isinf(rng.model_scan(np.zeros(3), np.zeros((0, 4)), np.zeros((0, 3)))).all()


def test_route_follows_the_drive():
    v = ROOMS[1]
    path = ideal_path(v.start, v.jitter, 30.0)
    carrot = route.Carrot(route.path(V.route(path)))
    progress = [carrot.step(p)[3] for p in path]
    assert (np.diff(progress) >= 0).all() and progress[-1] > 5.0
    rects, circles = v.scan_shapes(3.0)
    assert len(rects) == len(v.walls) + sum(k == "box" for k, *_ in v.clutter)
    assert len(circles) == sum(k == "cyl" for k, *_ in v.clutter) + len(v.people)
