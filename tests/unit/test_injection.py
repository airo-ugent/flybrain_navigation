"""Latency injection and dropout augmentation (flybrain/interfaces/injection.py)."""

from __future__ import annotations

import numpy as np
import pytest

from flybrain.interfaces import injection as inj


def test_latency_within_declared_bounds():
    rng = np.random.default_rng(1)
    draws = [inj.sample_latency(rng) for _ in range(500)]
    for k, (lo, hi) in inj.LATENCY_MS.items():
        v = np.array([d[k] for d in draws])
        assert lo <= v.min() and v.max() <= hi
    tot = np.array([inj.total_s(d) for d in draws])
    assert tot.min() >= 0.010 and tot.max() <= 0.066


def test_frame_delay():
    assert inj.delay_frames_n(0.0, 0.02) == 0
    assert inj.delay_frames_n(0.02, 0.02) == 1
    assert inj.delay_frames_n(0.021, 0.02) == 2
    x = np.arange(5.0)[:, None] * np.ones(3)
    y = inj.delay_frames(x, 2, np.full(3, -1.0))
    np.testing.assert_array_equal(y[:, 0], [-1, -1, 0, 1, 2])
    np.testing.assert_array_equal(inj.delay_frames(x, 0, np.zeros(3)), x)
    assert inj.delay_frames(x, 9, np.zeros(3)).shape == x.shape


def test_lost_camera_seen_set():
    rng = np.random.default_rng(2)
    got = [inj.lost_camera(rng) for _ in range(5000)]
    lost = [g for g in got if g is not None]
    assert len(lost) / len(got) == pytest.approx(inj.P_CAMERA_LOSS, abs=0.02)
    assert set(lost) == set(inj.SEEN_LOST)


def test_frame_loss_and_hold():
    rng = np.random.default_rng(3)
    lost = inj.frame_loss(rng, 50 * 3600, 0.02)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, lost.astype(int), 0])))[::2]
    assert lost.any() and np.median(runs) <= 10  # events of 1 to 10 frames (overlaps may join)
    assert 0.0005 < lost.mean() < 0.02  # rate 0.1 Hz x mean 110 ms
    x = np.arange(6.0)
    held = inj.hold(x, np.array([True, False, True, True, False, True]))
    np.testing.assert_array_equal(held, [0, 1, 1, 1, 4, 4])


def test_lidar_off():
    scan = np.ones((4, 2, 5), np.float32)
    off = inj.lidar_off(scan)
    assert np.isinf(off).all() and off.dtype == scan.dtype and np.isfinite(scan).all()
