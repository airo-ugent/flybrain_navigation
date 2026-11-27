"""Twin-gate statistics and comparison on synthetic data (sim/twin_gate)."""

from __future__ import annotations

import numpy as np
import pytest

from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from sim.twin_gate import gate, stats

RNG = np.random.default_rng(0)


def test_spatial_power_peaks_at_the_grating_frequency():
    f = 1 / 8
    wave = np.cos(2 * np.pi * f * LATTICE.xy[:, 0])
    contrast = np.broadcast_to(wave, (3, 2, len(wave))).copy()
    covered = np.ones((2, len(wave)), bool)
    p = stats.spatial_power(contrast, covered)
    means = {k: v.mean() for k, v in p.items()}
    assert max(means, key=means.get) == stats.spatial_name(f)
    assert all(v.shape == (6,) for v in p.values())  # frames x eyes


def test_band_power_finds_a_2_hz_flicker():
    t = np.arange(1000) * 0.02
    c = np.sin(2 * np.pi * 2.0 * t)[:, None] * np.ones(4)
    p = stats.band_power(c, 0.02)
    assert max(p, key=lambda k: p[k].mean()) == stats.band_name(1.0, 5.0)
    assert p[stats.band_name(1.0, 5.0)].mean() == pytest.approx(0.5, rel=0.05)  # variance of a unit sine


def test_camera_stats_shapes():
    cols = RNG.uniform(0.2, 0.8, (50, 2, 721))
    covered = np.zeros((2, 721), bool)
    covered[:, :600] = True
    s = stats.camera_stats(cols, covered, 0.02)
    assert s["contrast"].shape == (50, 1200)
    assert s["temporal_change"].shape == (49 * 1200,)


def test_scanner_stats():
    scan = np.full((2, 2, 4), 2.0)
    scan[0, 0, :2] = np.inf
    az = np.zeros((2, 4))
    origin = np.array([[0.5, 0.0], [-0.5, 0.0]])
    s = stats.scanner_stats(scan, az, origin)
    np.testing.assert_allclose(s["hit_fraction"], [0.5, 1, 1, 1])
    np.testing.assert_allclose(s["points"], [2, 4, 4, 4])
    np.testing.assert_allclose(s["plane_nearest"], [1.5, 1.5])  # scanner 2 at x = -0.5 looking +x
    assert len(s["range"]) == 14


def test_sonar_and_twist_stats():
    sonar = np.array([[1.0, np.inf], [2.0, 3.0]])
    s = stats.sonar_stats(sonar)
    np.testing.assert_allclose(s["echo_fraction"], [0.5, 1.0])
    np.testing.assert_allclose(s["reading"], [1.0, 2.0, 3.0])
    dt, v = 0.02, 0.3
    pose = np.stack([np.arange(10) * v * dt, np.zeros(10), np.zeros(10)], 1)
    cmd = np.tile([v, 0.0, 0.0], (10, 1))
    tw = stats.twist_stats(pose, cmd, dt)
    np.testing.assert_allclose(tw["v_x"], v)
    np.testing.assert_allclose(tw["err_v_x"], 0.0, atol=1e-12)


def test_distances():
    x = RNG.normal(size=2000)
    assert gate.distance("ks", x, x) == 0.0
    assert gate.distance("w1", x, x + 0.5) == pytest.approx(0.5)
    assert gate.distance("rel", np.ones(3), 1.2 * np.ones(3)) == pytest.approx(0.2)
    a = RNG.normal(size=(500, 3))
    assert gate.distance("ks_column", a, a) == 0.0


def test_compare_pass_table_and_verdicts():
    tab = {"camera": {"contrast": RNG.normal(size=(400, 5)), "luminance": RNG.uniform(size=400)}}
    same = gate.compare(tab, tab)
    assert {r["statistic"]: r["verdict"] for r in same} == {"contrast": "pass", "luminance": "no threshold"}
    assert gate.sensor_verdicts(same) == {"camera": "pass"}
    shifted = {
        "camera": {"contrast": tab["camera"]["contrast"] + 1.0, "luminance": tab["camera"]["luminance"]}
    }
    assert gate.sensor_verdicts(gate.compare(tab, shifted)) == {"camera": "fail"}
    only_unset = [{"sensor": "sonar", "verdict": "no threshold"}]
    assert gate.sensor_verdicts(only_unset) == {"sonar": "unset"}


def test_every_statistic_has_a_kind_and_thresholds_follow_docs04():
    s = stats.camera_stats(RNG.uniform(0.2, 0.8, (300, 2, 721)), np.ones((2, 721), bool), 0.02)
    names = set(s) | {"range", "hit_fraction", "points", "plane_nearest", "reading", "echo_fraction"}
    assert names <= set(gate.KIND)
    assert {k for k, v in gate.THRESHOLDS.items() if v is not None} == {"contrast"} | {
        stats.band_name(lo, hi) for lo, hi in stats.BANDS_HZ
    }


def test_pool_concatenates_frames():
    t = {"camera": {"contrast": np.zeros((3, 2))}}
    assert gate.pool([t, t])["camera"]["contrast"].shape == (6, 2)


def test_target_rows():
    r = gate.range_error(np.array([1.01, 2.02, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert r["pass"] and r["median_m"] == pytest.approx(0.01)
    assert not gate.range_error(np.array([1.2]), np.array([1.0]))["pass"]
    d = gate.detection_by_angle(np.array([0, 5, 12, 25]), np.array([1, 0, 1, 1]))
    assert d == {0.0: 0.5, 10.0: 1.0, 20.0: 1.0}
