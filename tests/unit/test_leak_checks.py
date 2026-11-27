"""Leak checks (docs/04 1.9 item 7): synthetic states with known answers."""

import numpy as np
import pytest

from analysis import leak_checks as lc
from flybrain.readout.goal import goal_features
from flybrain.readout.ridge import information_retained

N_BLOCKS, T, N = 10, 150, 30


def goal_episode(seed: int = 0):
    """Bearing and distance per step, block ids, and a random mixing of the goal features into N units."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_BLOCKS * T)
    phi = np.angle(np.exp(1j * (0.02 * t + rng.normal(0, 0.3, len(t)).cumsum() * 0.05)))
    d = 1.5 + np.sin(0.013 * t) + rng.uniform(-0.3, 0.3, len(t))
    return phi, np.clip(d, 0.0, 3.0), np.repeat(np.arange(N_BLOCKS), T), rng


def test_extended_basis_columns():
    f = lc.extended_goal_features(np.array([np.pi / 4]), np.array([1.0]))
    assert f.shape == (1, 3 + 4 + 6)
    np.testing.assert_allclose(f[0, :3], goal_features(np.array([np.pi / 4]), np.array([1.0]))[0])
    np.testing.assert_allclose(f[0, 3:5], [1.0, 0.0], atol=1e-12)  # sin 2phi, cos 2phi
    np.testing.assert_allclose(f[0, 7:], np.exp(-0.5 * (np.array([0, 0.5, 1, 1.5, 2, 2.5]) - 1) ** 2 / 0.25))


def test_planted_goal_signal_is_decoded_and_noise_is_not():
    phi, d, blocks, rng = goal_episode()
    f = goal_features(phi, d)
    x = f @ rng.normal(size=(3, N)) * 5 + rng.normal(size=(len(phi), N))
    assert lc.goal_r2(x, phi, d, blocks, extended=False) > 0.9
    assert lc.goal_r2(rng.normal(size=x.shape), phi, d, blocks, extended=False) < 0.02


def test_grey_states_give_r2_near_zero_and_the_check_passes():
    phi, _, blocks, rng = goal_episode(1)
    target = rng.normal(size=(len(phi), 2))
    grey = 3.0 + rng.normal(size=(len(phi), N))  # constant input plus background noise
    s = information_retained(grey, target, blocks)
    assert abs(s) < 0.01
    assert lc.pipeline_check(s, {"N1": [s, s - 0.001]})["passed"]
    leaky = grey + 2 * target @ rng.normal(size=(2, N))
    s1 = information_retained(leaky, target, blocks)
    res = lc.pipeline_check(s1, {"N1": [0.0, 0.0]})
    assert s1 > 0.5 and not res["passed"] and "Stage 1 is blocked" in res["verdict"]


def test_rung_median_fails_the_pipeline_check():
    assert not lc.pipeline_check(-0.02, {"N5": [0.0, 0.03, 0.05]})["passed"]
    assert lc.pipeline_check(-0.02, {"N5": [-0.1, 0.005, 0.05]})["passed"]


def test_goal_leak_rounds_and_verdicts():
    rungs = {"N1": np.array([0.20, 0.30]), "N3c": np.array([0.28, 0.32])}  # medians 0.25 and 0.30
    first = lc.goal_leak(0.305, rungs, delta=0.01)
    assert first == {"N1": True, "N3c": False}
    v = lc.goal_verdicts(first, lc.goal_leak(0.255, rungs, delta=0.01))
    assert v == {"N1": "passes once the goal basis gains the nonlinear basis", "N3c": "passes"}
    v = lc.goal_verdicts(first, lc.goal_leak(0.4, rungs, delta=0.01))
    assert v["N1"].startswith("goal-confounded") and v["N3c"] == "passes"


def test_teacher_goal_share():
    phi, d, blocks, rng = goal_episode(2)
    e = np.column_stack([np.cos(3 * phi), np.exp(-((d - 1.0) ** 2))]) + rng.normal(0, 0.1, (len(phi), 2))
    assert lc.e_on_goal_r2(e, phi, d, blocks, extended=True) == pytest.approx([0.98, 0.9], abs=0.06)
    assert (lc.e_on_goal_r2(rng.normal(size=e.shape), phi, d, blocks, extended=False) < 0.05).all()


def test_leak_check_cache_dir_is_the_pilot_rule():
    from flybrain.openloop.conditions import CACHE_ROOT
    from scripts import run_leak_checks as rlc

    assert rlc.cache_dir("m0", "ep-1", "T4.1") == CACHE_ROOT / "m0" / "ep-1" / "T4.1"
