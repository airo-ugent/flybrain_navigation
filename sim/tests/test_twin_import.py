"""Unit tests for sim/twin_import and the base URDF (no simulator)."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import numpy as np
import pytest

from sim.twin_import import reference as ref
from sim.twin_import.frames import BODY_TO_OPTICAL, matrix_to_quat_xyzw, rpy_to_matrix
from sim.twin_import.mimic_units import DEG_PER_RAD, corrected_gearing, scale_changed, to_usd
from sim.twin_import.urdf_model import UrdfModel

REPO = Path(__file__).resolve().parents[2]
TWIN = REPO / "sim" / "assets" / "base" / "base.urdf"


def test_optical_frame_axes():
    # optical z along the body boresight (+x), optical x to the right (-y), optical y down (-z)
    np.testing.assert_allclose(BODY_TO_OPTICAL[:, 2], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(BODY_TO_OPTICAL[:, 0], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(BODY_TO_OPTICAL[:, 1], [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(matrix_to_quat_xyzw(BODY_TO_OPTICAL), (-0.5, 0.5, -0.5, 0.5), atol=1e-12)


@pytest.mark.parametrize("rpy", [(0.1, -0.4, 2.0), (math.pi, 0, math.pi / 4), (0, 0, -3 * math.pi / 4)])
def test_quaternion_round_trip(rpy):
    r = rpy_to_matrix(*rpy)
    x, y, z, w = matrix_to_quat_xyzw(r)
    back = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    np.testing.assert_allclose(back, r, atol=1e-12)


def test_mimic_units():
    m, c = to_usd("revolute", "prismatic", 18.15, 0.01)  # a lever following a slide
    assert m == pytest.approx(18.15 * DEG_PER_RAD)
    assert c == pytest.approx(0.01 * DEG_PER_RAD)
    assert scale_changed(18.15, m)
    assert to_usd("prismatic", "revolute", 0.5, 0.0)[0] == pytest.approx(0.5 / DEG_PER_RAD)
    assert not scale_changed(0.5, to_usd("prismatic", "prismatic", 0.5, 0.0)[0])
    assert to_usd("revolute", "continuous", -2.0, 0.0)[0] == pytest.approx(-2.0)


def test_corrected_gearing_keeps_sign_and_refuses_unknown():
    m_si, m_usd = 18.15, 18.15 * DEG_PER_RAD
    assert corrected_gearing(-m_si, m_si, m_usd) == pytest.approx(-m_usd)  # PhysX sign form
    assert corrected_gearing(m_si, m_si, m_usd) == pytest.approx(m_usd)
    assert corrected_gearing(m_usd, m_si, m_usd) is None  # already USD units
    with pytest.raises(ValueError):
        corrected_gearing(3.0, m_si, m_usd)


SMALL_URDF = textwrap.dedent(
    """\
    <robot name="t">
      <link name="base_link"/><link name="a"/><link name="b"/><link name="c"/><link name="cam_link"/>
      <joint name="ja" type="continuous"><parent link="base_link"/><child link="a"/>
        <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/><axis xyz="0 0 1"/></joint>
      <joint name="jb" type="revolute"><parent link="a"/><child link="b"/>
        <limit lower="-1" upper="1" effort="1" velocity="1"/><mimic joint="ja" multiplier="2"/></joint>
      <joint name="jc" type="prismatic"><parent link="b"/><child link="c"/>
        <limit lower="0" upper="0.1" effort="1" velocity="1"/><mimic joint="jb" multiplier="1"/></joint>
      <joint name="jcam" type="fixed"><parent link="a"/><child link="cam_link"/>
        <origin xyz="0.5 0 0.2" rpy="0 0 0"/></joint>
    </robot>
    """
)


def test_urdf_model_small(tmp_path):
    p = tmp_path / "t.urdf"
    p.write_text(SMALL_URDF)
    m = UrdfModel.read(p)
    c = m.counts()
    assert (c["links"], c["joints"], c["mimic_joints"], c["driven_joints"]) == (5, 4, 2, 1)
    problems = m.mimic_problems()
    assert any("continuous" in s for s in problems)  # PhysX refuses a continuous leader
    assert any("itself a mimic" in s for s in problems)
    cam = m.sensor_frames()["cam_link"]
    np.testing.assert_allclose(cam[:3, 3], [1.0, 0.5, 0.2], atol=1e-12)  # rotated 90 deg by ja's origin


def test_twin_counts_and_mimics():
    m = UrdfModel.read(TWIN)
    c = m.counts()
    assert (c["links"], c["joints"], c["mimic_joints"]) == (68, 67, 8)
    assert m.mimic_problems() == []
    assert len(m.leaders()) == 8
    assert m.meshes == []
    scaled = 0
    for j in m.mimics():
        lead = m.joints[j.mimic_of]
        scaled += scale_changed(j.multiplier, to_usd(j.type, lead.type, j.multiplier, j.offset)[0])
    assert scaled == 8
    assert sum(n.endswith("_link") for n in m.sensor_frames()) == 31


def test_twin_fisheyes_match_docs05():
    from sim.twin_import.check_twin import check_fisheyes

    rows, issues = check_fisheyes(UrdfModel.read(TWIN))
    assert issues == []
    for row in rows:
        if "camera" in row:
            assert max(abs(v) for v in row["diff_mm"]) <= ref.ROUNDING_TOL_M * 1000


def test_eye_sampler_cameras_match_the_urdf():
    """The eye sampler's camera constants are the base URDF's fisheye frames."""
    from flybrain.frontend.eye_sampler import base_cameras
    from sim.twin_import.urdf_model import BASE_FISHEYES

    poses = UrdfModel.read(TWIN).link_poses()
    for cam in base_cameras():
        name = BASE_FISHEYES[cam.cam_id]
        np.testing.assert_allclose(cam.R_base_optical, poses[f"{name}_optical"][:3, :3], atol=1e-9)
        np.testing.assert_allclose(cam.front_face, poses[f"{name}_link"][:3, 3], atol=5e-4)
