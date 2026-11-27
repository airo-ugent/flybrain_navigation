"""Unit tests for the first twin scene's simulator-free parts: swerve model, script, room, sensors."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from flybrain.readout import hmc
from sim.scenes import room
from sim.sensors import range as rng
from sim.sensors.fisheye import INPUT_MAP, eye_cameras, read_map
from sim.tasks import safety
from sim.tasks.commands import CONTROL_PERIOD_S, EPISODE_S, command
from sim.tasks.log_episode import odometry_twist
from sim.twin_import import swerve as sw
from sim.twin_import.frames import BODY_TO_OPTICAL, matrix_to_quat_xyzw, rpy_to_matrix

REPO = Path(__file__).resolve().parents[2]
TWIN = REPO / "sim" / "assets" / "base" / "base.urdf"
SWERVE = sw.Swerve(
    xy=np.array([[0.2475, 0.2], [0.2475, -0.2], [-0.2475, 0.2], [-0.2475, -0.2]]), wheel_radius=0.0508
)


@pytest.mark.parametrize(
    "twist", [(0.3, 0.0, 0.0), (0.0, 0.2, 0.0), (0.0, 0.0, 0.5), (0.25, 0.075, 0.3), (-0.2, -0.1, -0.4)]
)
def test_inverse_then_forward_is_identity(twist):
    steer, rate = SWERVE.inverse(twist, np.zeros(4))
    np.testing.assert_allclose(SWERVE.forward(steer, rate), twist, atol=1e-12)


def test_ik_matches_docs05_formula_and_flips():
    steer, rate = SWERVE.inverse((0.25, 0.075, 0.3), np.zeros(4))
    x, y = SWERVE.xy.T
    np.testing.assert_allclose(steer, np.arctan2(0.075 + 0.3 * x, 0.25 - 0.3 * y), atol=1e-12)
    assert (rate > 0).all()
    steer_b, rate_b = SWERVE.inverse((-0.3, 0.0, 0.0), np.zeros(4))  # backwards: flip, never turn by pi
    np.testing.assert_allclose(steer_b, 0.0, atol=1e-12)
    np.testing.assert_allclose(rate_b, -0.3 / 0.0508)


def test_stopped_modules_keep_their_angle():
    now = np.array([0.3, -0.2, 1.0, 2.0])
    steer, rate = SWERVE.inverse((0.0, 0.0, 0.0), now)
    np.testing.assert_array_equal(steer, now)
    np.testing.assert_array_equal(rate, 0.0)


def test_steer_target_is_nearest_the_current_angle():
    steer, rate = SWERVE.inverse((0.3, 0.0, 0.0), np.full(4, math.pi + 0.1))
    np.testing.assert_allclose(steer, math.pi, atol=1e-12)  # a turn of 0.1 with the wheel reversed
    assert (rate < 0).all()
    steer, rate = SWERVE.inverse((0.3, 0.0, 0.0), np.full(4, 1.25 * math.pi))
    np.testing.assert_allclose(steer, math.pi, atol=1e-12)  # flipped: wheel reversed
    assert (rate < 0).all()


def test_steer_target_stays_clear_of_the_joint_wrap():
    """Targets within +-STEER_EDGE for readings across the joint's reported range [-2 pi, 2 pi], within pi
    of a reading inside the edge; the twist is kept (docs/decisions/wp3-pose-check-bound.md)."""
    g = np.random.default_rng(1)
    for _ in range(500):
        now = g.uniform(-2 * math.pi, 2 * math.pi, 4)
        twist = g.normal(0, 0.3, 3)
        steer, rate = SWERVE.inverse(twist, now)
        assert np.abs(steer).max() <= sw.STEER_EDGE + 1e-12
        inside = np.abs(now) <= sw.STEER_EDGE
        assert np.abs(steer - now)[inside].max(initial=0.0) <= math.pi + 1e-12
        np.testing.assert_allclose(SWERVE.forward(steer, rate), twist, atol=1e-12)
    a = 1.5 * math.pi + 0.05  # heading 0.1 rad past the reading: the nearest target 1.5 pi + 0.05 is past
    steer, rate = SWERVE.inverse(
        (0.3 * math.cos(a), 0.3 * math.sin(a), 0.0), np.full(4, 1.5 * math.pi - 0.05)
    )
    np.testing.assert_allclose(steer, a - math.pi, atol=1e-12)  # the edge, so flip: wheel reversed
    assert np.abs(steer).max() <= sw.STEER_EDGE
    assert (rate < 0).all()


def test_turning_heading_never_walks_the_steer_to_the_wrap():
    """A heading command turning through 10 rad: the followed angle stays within the edge (the rule before
    2026-10-10 walked it to 10 rad, past the joint's 2 pi wrap)."""
    steer = np.zeros(4)
    for a in np.arange(0.0, 10.0, 0.05):
        steer, rate = SWERVE.inverse((0.3 * math.cos(a), 0.3 * math.sin(a), 0.0), steer)
        np.testing.assert_allclose(SWERVE.forward(steer, rate), (0.3 * math.cos(a), 0.3 * math.sin(a), 0.0),
                                   atol=1e-12)  # fmt: skip
        assert np.abs(steer).max() <= sw.STEER_EDGE


def test_hm_c_saturation_smoothing():
    np.testing.assert_allclose(hmc.hm_c((0.2, 0.4)), (0.2, 0.1, 0.4))  # kappa_c 0.25
    twist = hmc.hm_c(hmc.saturate((0.6, 1.0)))
    np.testing.assert_allclose(np.hypot(*twist[:2]), hmc.V_CAP)
    np.testing.assert_allclose(twist[1:], (hmc.KAPPA_C, 1.0))  # omega kept, v_y = kappa_c omega at the cap
    np.testing.assert_allclose(hmc.saturate((-0.6, 0.0)), (-hmc.V_CAP, 0.0))
    np.testing.assert_allclose(hmc.smooth((0, 0, 0), (1, 1, 1), 0.020), 0.5)  # T / tau = 20 / 40


def test_integrate_turns_a_quarter_circle():
    pose = np.zeros(3)
    for _ in range(1000):
        pose = sw.integrate(pose, (math.pi / 2, 0.0, math.pi / 2), 0.001)  # radius 1 m, 1 s
    np.testing.assert_allclose(pose, (1.0, 1.0, math.pi / 2), atol=1e-6)


def test_swerve_geometry_from_urdf():
    s = sw.Swerve.from_urdf(TWIN)
    np.testing.assert_allclose(s.xy, SWERVE.xy)
    assert s.wheel_radius == pytest.approx(0.0508)


def path():
    pose, cmd, out = np.array(room.START, dtype=float), np.zeros(3), []
    for k in range(round(EPISODE_S / CONTROL_PERIOD_S)):
        vx, w, _ = command(k * CONTROL_PERIOD_S)
        cmd = hmc.smooth(cmd, hmc.hm_c(hmc.saturate((vx, w))), CONTROL_PERIOD_S)
        pose = sw.integrate(pose, cmd, CONTROL_PERIOD_S)
        out.append(pose)
    return np.array(out)


def test_script_clearance():
    static = safety.obstacles()
    gaps = [safety.clearance(p, np.array([[50.0, 50.0]]), 0.0, static)[0] for p in path()[::5]]
    assert min(gaps) >= 0.3


def test_clutter_crosses_the_scan_plane():
    assert all(h > rng.LIDARS["S01"][0][2] for *_, h, _ in room.CLUTTER)


def test_ray_patterns():
    starts, dirs = rng.lidar_rays()
    assert rng.N_LIDAR == 1651 and starts.shape == dirs.shape == (2 * 1651, 3)
    np.testing.assert_allclose(starts[:, 2], 0.197)
    az = rng.lidar_azimuth()
    np.testing.assert_allclose(az[:, 825], [math.pi / 4, -3 * math.pi / 4])  # middle ray on the boresight
    s, d = rng.sonar_rays()
    assert s.shape == d.shape == (8 * rng.N_SONAR_RAYS, 3)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0)
    axes = d[:: rng.N_SONAR_RAYS]
    yaws = [yaw for _, yaw in rng.SONARS.values()]
    np.testing.assert_allclose(axes[:, :2], np.stack([np.cos(yaws), np.sin(yaws)], 1), atol=1e-12)
    off = np.degrees(np.arccos(np.clip((d.reshape(8, -1, 3) * axes[:, None]).sum(-1), -1, 1)))
    assert off.max() == pytest.approx(rng.SONAR_HALF_ANGLE_DEG)


def synthetic_map():
    cams = []
    for cid, yaw, face in (("C01", 0.0, (0.3248, 0.0, 0.246)), ("C03", math.pi / 2, (0.0, 0.2838, 0.246))):
        r = rpy_to_matrix(0, 0, yaw) @ BODY_TO_OPTICAL
        model = {
            "width": 240,
            "height": 150,
            "f": 57.5,
            "cx": 119.5625,
            "cy": 74.5625,
            "k": [0.07, 0.0061, -0.0018, -0.00037],
        }
        cams.append({"cam_id": cid, "R_base_optical": r.tolist(), "front_face": list(face), "model": model})
    return {"components": {"cameras": {"record": {"cameras": cams}}}}


def test_eye_cameras_on_the_image_plane():
    c01, c03 = eye_cameras(synthetic_map())
    np.testing.assert_allclose(c01.pos, (0.3190, 0.0, 0.246), atol=1e-12)
    np.testing.assert_allclose(c03.pos, (0.0, 0.2780, 0.246), atol=1e-12)
    assert c01.quat_xyzw == pytest.approx(matrix_to_quat_xyzw(BODY_TO_OPTICAL))
    assert (c01.width, c01.height, c01.f) == (240, 150, 57.5)


@pytest.mark.skipif(not (INPUT_MAP / "input_map.yaml").is_file(), reason="needs the frozen input map")
def test_eye_cameras_from_the_frozen_map():
    cams = eye_cameras(read_map())
    assert [c.cam_id for c in cams] == ["C01", "C02", "C03", "C04"]
    np.testing.assert_allclose(cams[1].pos, (-0.3280, 0.0, 0.246), atol=1e-9)


def test_odometry_twist_in_the_body_frame():
    t = np.arange(0, 1, 0.02)
    pose = np.stack(
        [np.cos(1.0) * 0.1 * t, np.sin(1.0) * 0.1 * t, np.ones_like(t)], 1
    )  # along a 1 rad heading
    np.testing.assert_allclose(odometry_twist(pose, 0.02), np.tile([0.1, 0.0, 0.0], (len(t), 1)), atol=1e-12)
