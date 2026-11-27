"""Teacher: planner and carrot, MPPI in HM-c, the y_free chain and its shared noise (docs/04 1.5)."""

import math

import numpy as np

from flybrain.readout import hmc
from flybrain.teacher import grid as G
from flybrain.teacher import labels, mppi, planner

ROOM = (8.0, 6.0)
WALLS = [(4.05, 0, 0.1, 6.2), (-4.05, 0, 0.1, 6.2), (0, 3.05, 8.0, 0.1), (0, -3.05, 8.0, 0.1)]
BOUNDS = (-4.5, -3.5, 4.5, 3.5)
ORIGINS = np.array([[0.265, 0.2175], [-0.265, -0.2175]])
AZ = np.stack([np.linspace(-2.4, 2.4, 721) + yaw for yaw in (math.pi / 4, -3 * math.pi / 4)])


def _scan(pose, boxes=()):
    """Ranges (2, 721) from both scanners to the room walls and axis-aligned boxes (cx, cy, sx, sy)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    o = ORIGINS @ np.array([[c, s], [-s, c]]) + pose[:2]
    a = AZ + pose[2]
    dx, dy = np.cos(a), np.sin(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.maximum((ROOM[0] / 2 - o[:, :1]) / dx, (-ROOM[0] / 2 - o[:, :1]) / dx)
        ty = np.maximum((ROOM[1] / 2 - o[:, 1:]) / dy, (-ROOM[1] / 2 - o[:, 1:]) / dy)
        r = np.minimum(tx, ty)
        for cx, cy, sx, sy in boxes:  # slab test
            t1x, t2x = (cx - sx / 2 - o[:, :1]) / dx, (cx + sx / 2 - o[:, :1]) / dx
            t1y, t2y = (cy - sy / 2 - o[:, 1:]) / dy, (cy + sy / 2 - o[:, 1:]) / dy
            tn = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
            tf = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
            r = np.where((tn <= tf) & (tn > 0), np.minimum(r, tn), r)
    return r


def _episode(boxes=(), n=60):
    pose = np.column_stack([np.linspace(-3.0, -1.8, n), np.full(n, -0.5), np.zeros(n)])
    twist = np.column_stack([np.full(n, 0.2), np.zeros(n), np.zeros(n)])
    scan = np.stack([_scan(p, boxes) for p in pose])
    return {"t": np.arange(n) * 0.02, "odom_pose": pose, "twist_fk": twist, "scan": scan, "lidar_azimuth": AZ,
            "lidar_origin": ORIGINS, "floor_rects": np.array(WALLS), "floor_bounds": np.array(BOUNDS),
            "route": np.array([[-3.0, -0.5], [3.0, -0.5]])}  # fmt: skip


def test_planner_finds_the_known_shortest_route():
    g = G.floor_plan([(1.05, 0.75, 0.1, 1.5)], (0.0, 0.0, 2.0, 2.0), res=0.1)  # wall at column 10, rows 0-14
    assert g.occ[:15, 10].all() and not g.occ[15:, 10].any() and g.occ.sum() == 15
    ctg = planner.cost_to_go(g, ~g.occ, np.array([1.55, 0.05]))
    start = np.array([0.55, 0.05])
    np.testing.assert_allclose(ctg[0, 5], 0.1 * (20 + 10 * math.sqrt(2)), rtol=1e-12)
    pts = planner.route(g, ctg, start)
    np.testing.assert_allclose(np.hypot(*np.diff(pts, axis=0).T).sum(), ctg[0, 5], rtol=1e-12)
    assert np.all(pts[np.abs(pts[:, 0] - 1.05) < 0.05, 1] > 1.5)  # crosses the wall's column above it


def test_carrot_sits_2_5_m_ahead_or_at_the_goal():
    g = G.floor_plan([], (0.0, 0.0, 10.0, 4.0))
    goal = np.array([9.525, 2.025])
    ctg = planner.cost_to_go(g, ~g.occ, goal)
    xy = np.array([1.025, 2.025])
    np.testing.assert_allclose(planner.carrot(g, ctg, xy, goal), xy + np.array([2.5, 0.0]), atol=1e-9)
    near = np.array([8.525, 2.025])
    np.testing.assert_array_equal(planner.carrot(g, ctg, near, goal), goal)


def _drive(occ_disc=None, person=None, steps=600):
    """Closed loop toward a carrot at (4, 0); returns the base path and the person's path."""
    g = G.floor_plan([], (-2.0, -3.0, 6.0, 3.0))
    if occ_disc is not None:
        xc = g.origin[0] + (np.arange(g.occ.shape[1]) + 0.5) * g.res
        yc = g.origin[1] + (np.arange(g.occ.shape[0]) + 0.5) * g.res
        g = g._replace(occ=np.hypot(xc[None] - occ_disc[0], yc[:, None] - occ_disc[1]) <= occ_disc[2])
    clear = G.clearance(g)
    people = np.empty((0, 4)) if person is None else np.array([person], float)
    pose, twist, chain, path, seen = np.zeros(3), np.zeros(2), mppi.start(), [], []
    for k in range(steps):
        cmd, chain = mppi.step(chain, pose, twist, np.array([4.0, 0.0]), g, clear, people, 0, k)
        pose = mppi.rollout(pose, twist, cmd[None, None])[0, 0]
        twist = 0.5 * (twist + cmd)  # the smoothing the rollout applied
        people[:, :2] += mppi.DT * people[:, 2:]
        path.append(pose.copy())
        seen.append(people[:, :2].copy())
    return np.array(path), np.array(seen)


def test_mppi_steers_around_an_occupied_disc():
    path, _ = _drive(occ_disc=(1.5, 0.0, 0.3))
    gap = np.hypot(path[:, 0] - 1.5, path[:, 1]) - 0.3 - mppi.R_BODY
    assert gap.min() > 0.0, gap.min()
    assert path[-1, 0] > 3.0


def test_mppi_steers_around_a_person_walking_towards_it():
    path, seen = _drive(person=(4.0, 0.0, -0.3, 0.0))
    gap = np.hypot(*(path[:, :2] - seen[:, 0]).T) - mppi.R_PERSON - mppi.R_BODY
    assert gap.min() > 0.0, gap.min()
    assert (path[:, 0] > seen[:, 0, 0]).any()  # passed the person


def test_y_free_equals_y_without_clutter_and_differs_with_it():
    lab = labels.label(_episode(), seed=3)
    np.testing.assert_array_equal(lab["y"], lab["y_free"])
    assert np.all(lab["e"] == 0)
    np.testing.assert_allclose(lab["d_c"][0], 2.5, atol=0.06)
    box = labels.label(_episode([(-0.8, -0.5, 0.4, 0.4)]), seed=3)
    np.testing.assert_array_equal(box["y_free"], lab["y_free"])
    assert np.abs(box["e"]).max() > 0.01


def test_the_chain_shares_the_noise_draws():
    np.testing.assert_array_equal(mppi.noise(5, 17), mppi.noise(5, 17))
    assert not np.array_equal(mppi.noise(5, 17), mppi.noise(5, 18))
    floor = G.floor_plan(WALLS, BOUNDS)
    clear = G.clearance(floor)
    pose, carrot = np.array([-3.0, -0.5, 0.0]), np.array([-0.5, -0.5])
    a, b, c = mppi.start(), mppi.start(), mppi.start()
    for k in range(5):  # same map: same seed gives the same command, another seed does not
        ya, a = mppi.step(a, pose, np.zeros(2), carrot, floor, clear, np.empty((0, 4)), 1, k)
        yb, b = mppi.step(b, pose, np.zeros(2), carrot, floor, clear, np.empty((0, 4)), 1, k)
        yc, c = mppi.step(c, pose, np.zeros(2), carrot, floor, clear, np.empty((0, 4)), 2, k)
    np.testing.assert_array_equal(ya, yb)
    assert not np.array_equal(ya, yc)


def test_dart_noise_is_registered_and_saturated():
    cmd = np.array([0.4, 0.0])
    a, b = mppi.dart(cmd, 0, 3), mppi.dart(cmd, 0, 3)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, mppi.dart(cmd, 0, 4))
    assert a[0] >= 0 and np.hypot(a[0], mppi.KAPPA_C * a[1]) <= mppi.V_CAP + 1e-12
    np.testing.assert_allclose(hmc.hm_c(a)[1], hmc.KAPPA_C * a[1])
    np.testing.assert_allclose(
        mppi.saturate(np.array([0.4, 1.0])), hmc.saturate((0.4, 1.0))
    )  # the shared cap


def test_people_states_come_from_logged_positions():
    z = _episode()
    n = len(z["t"])
    walk = np.column_stack([np.linspace(-1.0, -1.6, n), np.full(n, -0.5)])  # towards the base, 0.5 m/s
    z["people_pose"] = np.stack([walk, np.full((n, 2), np.nan)], 1)  # a second person absent
    lab = labels.label(z, seed=3)
    assert np.abs(lab["e"]).max() > 0.01


def test_people_velocities_are_causal():
    t = np.arange(5) * 0.02
    xy = np.zeros((5, 1, 2))
    xy[3:, 0, 0] = 1.0  # a jump between steps 2 and 3
    v = labels.people_states(xy, t)[:, 0, 2]
    np.testing.assert_array_equal(v[:3], 0.0)  # steps before the jump do not see it
    np.testing.assert_allclose(v[3:], [50.0, 0.0])


def test_noise_ceiling():
    e = np.random.default_rng(0).normal(size=(100, 2))
    np.testing.assert_allclose(labels.noise_ceiling(e, e), 1.0)
    assert np.isnan(labels.noise_ceiling(np.zeros((10, 2)), np.zeros((10, 2)))).all()
    assert isinstance(labels.PARAMS["k"], int) and labels.PARAMS["k"] == mppi.K
