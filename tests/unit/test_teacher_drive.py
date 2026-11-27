"""The teacher drive of T1 episodes (flybrain/teacher/drive.py; PI decision 24, docs/04 1.4 and 1.5): the
noise schedule, the end rule and the teacher step on a synthetic room, without Isaac. Smoke settings."""

import math

import numpy as np

from flybrain.metrics.navigation import ARRIVAL, GOAL_M
from flybrain.readout import hmc
from flybrain.teacher import drive as td
from flybrain.teacher import grid as G
from flybrain.teacher import labels, mppi

ROOM = (8.0, 6.0)
WALLS = [(4.05, 0, 0.1, 6.2), (-4.05, 0, 0.1, 6.2), (0, 3.05, 8.0, 0.1), (0, -3.05, 8.0, 0.1)]
BOUNDS = (-4.5, -3.5, 4.5, 3.5)
ORIGINS = np.array([[0.265, 0.2175], [-0.265, -0.2175]])
AZ = np.stack([np.linspace(-2.4, 2.4, 481) + yaw for yaw in (math.pi / 4, -3 * math.pi / 4)])
BOX = (0.0, -0.5, 0.4, 0.4)  # clutter: in the scan, not in the floor plan
GOAL = np.array([1.6, -0.5])


def scan(pose, boxes=(BOX,)):
    """Ranges (2, R) from both scanners to the room walls and axis-aligned boxes (cx, cy, sx, sy)."""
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


def carrot_of(pose, goal):
    """A straight-line carrot: 2.5 m toward the goal, or the goal."""
    d = goal - pose[:2]
    n = np.hypot(*d)
    return goal if n <= 2.5 else pose[:2] + 2.5 * d / n


def run(noise: bool, steps: int, walker=None, blink: bool = False):
    """Teacher-driven kinematic episode from (-1.8, -0.5) facing +x through the twin's command stages;
    walker (x, y, v_x, v_y) at t = 0 adds one person at constant velocity, states as t1_batch gives them;
    blink: the box is out of the scan on every other step."""
    drv = td.Driver(WALLS, BOUNDS, ORIGINS, 4, noise)
    pose, twist, cmd = np.array([-1.8, -0.5, 0.0]), np.zeros(2), np.zeros(3)
    log = {k: [] for k in ("pose", "twist", "carrot", "scan", "u", "y", "people", "twist_after")}
    why = None
    for k in range(steps):
        z = scan(pose, () if blink and k % 2 else (BOX,))
        carrot = carrot_of(pose, GOAL)
        people = np.empty((0, 4))
        if walker:
            w = np.asarray(walker, float)
            people = td.people_states(w[:2] + k * mppi.DT * w[2:], w[:2] + (k - 1) * mppi.DT * w[2:])
        u, y = drv.step(k, pose, twist, carrot, z, AZ, people)
        for key, val in zip(list(log)[:7], (pose, twist, carrot, z, u, y, people[:, :2]), strict=True):
            log[key].append(np.array(val))
        gap = max(
            0.0, np.hypot(*np.maximum(np.abs(pose[:2] - BOX[:2]) - np.array(BOX[2:]) / 2, 0)) - mppi.R_BODY
        )
        why = td.end(pose, GOAL, gap)
        if why:
            break
        cmd = hmc.smooth(cmd, hmc.hm_c(hmc.saturate(u)), mppi.DT)  # as sim/tasks/t1_batch.py
        twist = cmd[[0, 2]]
        pose = mppi.rollout(pose, twist, np.zeros((1, 1, 2)) + cmd[[0, 2]])[0, 0]
        log["twist_after"].append(twist)  # the twist after step k's physics: t1_batch's twist_fk
    return {k: np.array(v) for k, v in log.items()}, why


def test_half_of_a_batch_drives_with_noise():
    flags = [td.noised(e) for e in range(16)]
    assert sum(flags) == 8 and flags[1] and not flags[0]


def test_noise_moves_the_drive_not_the_label():
    clean, _ = run(False, 40)
    np.testing.assert_array_equal(clean["u"], clean["y"])
    drv = td.Driver(WALLS, BOUNDS, ORIGINS, 4, True)
    rows = zip(clean["pose"], clean["twist"], clean["carrot"], clean["scan"], clean["y"], strict=True)
    for k, (p, t, c, z, y) in enumerate(rows):
        u_noised, y_noised = drv.step(k, p, t, c, z, AZ, np.empty((0, 4)))
        np.testing.assert_array_equal(y_noised, y)  # the chain never sees the noised command
        np.testing.assert_array_equal(u_noised, mppi.dart(y, 4, k))  # noise from (seed, k): reproducible
        assert not np.array_equal(u_noised, y)


def test_dart_noise_is_20_percent_of_the_range():
    np.testing.assert_allclose(mppi.DART_SD, 0.2 * np.array([hmc.V_CAP, 2 * mppi.OMEGA_MAX]))
    mid = np.array([0.2, 0.0])
    d = np.array([mppi.dart(mid, 0, k) for k in range(4000)]) - mid
    np.testing.assert_allclose(d[:, 1].std(), mppi.DART_SD[1], rtol=0.1)  # omega rarely saturates here


def test_end_rule_contact_first_then_goal():
    goal = np.array([1.0, 0.0])
    assert td.end(np.array([0.0, 0.0, 0.0]), goal, 0.3) is None
    assert td.end(np.array([1.0 - GOAL_M, 0.0, 0.0]), goal, 0.3) == ARRIVAL
    assert td.end(np.array([1.0, 0.0, 0.0]), goal, 0.0) == "contact"


def test_people_states_are_backward_differences():
    rows = td.people_states([[1.0, 2.0]], [[0.99, 2.0]])
    np.testing.assert_allclose(rows, [[1.0, 2.0, 0.5, 0.0]])
    assert td.people_states(np.empty((0, 2)), np.empty((0, 2))).shape == (0, 4)


def test_the_teacher_reaches_the_goal_round_clutter_it_sees_only_in_the_scan():
    log, why = run(False, 700)
    assert why == ARRIVAL, why
    gap = np.hypot(*np.maximum(np.abs(log["pose"][:, :2] - BOX[:2]) - np.array(BOX[2:]) / 2, 0).T)
    assert gap.min() > mppi.R_BODY  # never closer than the body radius to the box
    assert np.abs(log["pose"][:, 1] - BOX[1]).max() > 0.3  # it left the straight line


def test_offline_labels_reproduce_the_driven_label():
    """Streams as sim/tasks/t1_batch.py records them: twist_obs the twist the teacher read at the
    observation, twist_fk the twist after the step's physics (one step later)."""
    log, why = run(True, 25)
    assert why is None
    n = len(log["y"])

    def full(tw):  # (v_x, omega) to (v_x, v_y, omega)
        return np.column_stack([tw[:, 0], np.zeros(len(tw)), tw[:, 1]])

    z = {"t": np.arange(n) * mppi.DT, "odom_pose": log["pose"], "scan": log["scan"], "lidar_azimuth": AZ,
         "twist_obs": full(log["twist"]), "twist_fk": full(log["twist_after"]),
         "lidar_origin": ORIGINS, "floor_rects": np.array(WALLS), "floor_bounds": np.array(BOUNDS),
         "route": np.array([[-1.8, -0.5], [1.6, -0.5]]), "carrot": log["carrot"]}  # fmt: skip
    np.testing.assert_array_equal(z["twist_fk"][:-1], z["twist_obs"][1:])  # the one-step shift
    np.testing.assert_array_equal(labels.label(z, seed=4)["y"], log["y"])
    del z["twist_obs"]  # labelled from the post-step twist the labels drift from the driven y
    assert not np.array_equal(labels.label(z, seed=4)["y"], log["y"])


def test_offline_labels_reproduce_the_driven_label_with_a_walker_to_round_off():
    """Offline, people velocities divide by diff(t) and step 0 copies step 1's; online they divide by DT and
    step 0 differences against the position at -DT. A constant-velocity walker gives the same states up to
    round-off, so y reproduces to round-off, not bit-exactly."""
    log, why = run(True, 60, walker=(-3.0, 1.0, 0.5, 0.0))
    assert why is None
    n = len(log["y"])
    tw = np.column_stack([log["twist"][:, 0], np.zeros(n), log["twist"][:, 1]])
    z = {"t": np.arange(n) * mppi.DT, "odom_pose": log["pose"], "scan": log["scan"], "lidar_azimuth": AZ,
         "twist_obs": tw, "lidar_origin": ORIGINS, "floor_rects": np.array(WALLS),
         "floor_bounds": np.array(BOUNDS), "route": np.array([[-1.8, -0.5], [1.6, -0.5]]),
         "carrot": log["carrot"], "people_pose": log["people"]}  # fmt: skip
    np.testing.assert_allclose(labels.label(z, seed=4)["y"], log["y"], rtol=0, atol=1e-12)


def test_offline_labels_reproduce_the_driven_label_round_a_standing_person():
    """Decision 32: a person standing below the box, where the teacher would pass, is a disc in the field,
    so the teacher turns over the box at once; the labeller, reading the recorded people_pose and people_vel
    (decision 30), builds the same field and reproduces the driven label exactly."""
    log, why = run(True, 60, walker=(0.0, -1.5, 0.0, 0.0))
    assert why is None
    assert log["pose"][-1, 1] > log["pose"][0, 1] + 0.1  # over the box, away from the person
    n = len(log["y"])
    tw, still = np.column_stack([log["twist"][:, 0], np.zeros(n), log["twist"][:, 1]]), np.zeros((n, 1, 2))
    z = {"t": np.arange(n) * mppi.DT, "odom_pose": log["pose"], "scan": log["scan"], "lidar_azimuth": AZ,
         "twist_obs": tw, "lidar_origin": ORIGINS, "floor_rects": np.array(WALLS),
         "floor_bounds": np.array(BOUNDS), "route": np.array([[-1.8, -0.5], [1.6, -0.5]]),
         "carrot": log["carrot"], "people_pose": log["people"], "people_vel": still}  # fmt: skip
    np.testing.assert_array_equal(labels.label(z, seed=4)["y"], log["y"])


def test_offline_labels_reproduce_the_driven_label_with_the_occupancy_memory(monkeypatch):
    """The box blinks in and out of the scan; the teacher keeps its hits for grid.MEMORY_S, and the labeller,
    building the grid the same way from the logged scans, reproduces the driven label exactly; without the
    memory it does not."""
    log, why = run(True, 60, blink=True)
    assert why is None
    n = len(log["y"])
    tw = np.column_stack([log["twist"][:, 0], np.zeros(n), log["twist"][:, 1]])
    z = {"t": np.arange(n) * mppi.DT, "odom_pose": log["pose"], "scan": log["scan"], "lidar_azimuth": AZ,
         "twist_obs": tw, "lidar_origin": ORIGINS, "floor_rects": np.array(WALLS),
         "floor_bounds": np.array(BOUNDS), "route": np.array([[-1.8, -0.5], [1.6, -0.5]]),
         "carrot": log["carrot"]}  # fmt: skip
    np.testing.assert_array_equal(labels.label(z, seed=4)["y"], log["y"])
    monkeypatch.setattr(G, "MEMORY_S", 0.0)
    assert not np.array_equal(labels.label(z, seed=4)["y"], log["y"])


def test_offline_labels_reproduce_the_driven_label_with_a_back_off(monkeypatch):
    """Decision 34: in a 1.6 m corridor a standing person seals the way; the teacher stalls, backs off along
    its own track, and the labeller, stepping the chain along the logged poses, reproduces every driven
    command. Shortened stall and back-off times and fewer samples keep the test quick."""
    for name, value in (("K", 128), ("SLOW_S", 1.0), ("BACK_AFTER_S", 0.5)):
        monkeypatch.setattr(mppi, name, value)
    walls = [(2.0, 0.85, 12.0, 0.1), (2.0, -0.85, 12.0, 0.1)]
    bounds = (-4.5, -1.5, 8.5, 1.5)
    az, z_scan = np.full((2, 4), 0.3), np.full((2, 4), np.inf)  # no scan hits: the floor plan and the person
    person = np.array([[2.5, 0.0, 0.0, 0.0]])
    drv = td.Driver(walls, bounds, ORIGINS, 4, True)
    pose, twist, cmd = np.array([-1.0, 0.0, 0.0]), np.zeros(2), np.zeros(3)
    log = {k: [] for k in ("pose", "twist", "y")}
    for k in range(500):
        u, y = drv.step(k, pose, twist, (5.0, 0.0), z_scan, az, person)
        for key, val in zip(log, (pose, twist, y), strict=True):
            log[key].append(np.array(val))
        cmd = hmc.smooth(cmd, hmc.hm_c(hmc.saturate(u)), mppi.DT)
        twist = cmd[[0, 2]]
        pose = mppi.rollout(pose, twist, np.zeros((1, 1, 2)) + twist)[0, 0]
    log = {k: np.array(v) for k, v in log.items()}
    assert drv.chain.last > 0 and log["y"][:, 0].min() < -0.9 * mppi.V_REV  # it backed off
    n = len(log["y"])
    tw = np.column_stack([log["twist"][:, 0], np.zeros(n), log["twist"][:, 1]])
    z = {"t": np.arange(n) * mppi.DT, "odom_pose": log["pose"], "scan": np.repeat(z_scan[None], n, 0),
         "lidar_azimuth": az, "twist_obs": tw,
         "lidar_origin": ORIGINS, "floor_rects": np.array(walls), "floor_bounds": np.array(bounds),
         "route": np.array([[-1.0, 0.0], [5.0, 0.0]]), "carrot": np.tile([5.0, 0.0], (n, 1)),
         "people_pose": np.repeat(person[None, :, :2], n, 0), "people_vel": np.zeros((n, 1, 2))}  # fmt: skip
    np.testing.assert_array_equal(labels.label(z, seed=4)["y"], log["y"])
