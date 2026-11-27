"""Unit tests for the in-process controller's pure stages (simulator-free, CPU)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")

from flybrain.frontend.eye_sampler.sampler import SamplerMatrix, SamplerParams  # noqa: E402
from flybrain.openloop import cache  # noqa: E402
from flybrain.readout.ridge import LAMBDAS  # noqa: E402
from sim.tasks import controller as ctl  # noqa: E402

CAMS = ("C01", "C02", "C03", "C04")


def sampler(seed: int = 0, h: int = 6, w: int = 8) -> SamplerMatrix:
    rng = np.random.default_rng(seed)
    mats = {
        k: sp.random(1442, h * w, density=0.05, random_state=seed + i, format="csr")
        for i, k in enumerate(CAMS)
    }
    covered = rng.random((2, 721)) < 0.8
    z = np.zeros((2, 721))
    return SamplerMatrix(
        mats, covered, z, z, np.zeros((2, 721, 4)), CAMS, (h, w), SamplerParams(), "c", "d", "s"
    )


def test_luminance_matches_the_cache():
    rgb = np.random.default_rng(1).integers(0, 256, (4, 6, 8, 3), dtype=np.uint8)
    got = ctl.luminance(torch.as_tensor(rgb)).numpy()
    np.testing.assert_allclose(got, cache.luminance(rgb), rtol=1e-6, atol=1e-7)


def test_torch_sampler_matches_the_numpy_sampler():
    s = sampler()
    lum = np.random.default_rng(2).random((4, 6, 8))
    got = ctl.Sampler(s, "cpu")(torch.as_tensor(lum, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(got, s.sample(lum), rtol=1e-5, atol=1e-6)
    assert (got[~s.covered] == s.params.grey).all()


def test_online_adaptation_matches_the_cache():
    covered = np.random.default_rng(3).random((2, 721)) < 0.7
    cols = np.random.default_rng(4).random((50, 2, 721)) + np.linspace(0.2, 1.0, 50)[:, None, None]
    a = ctl.Adaptation(covered, 0.5)
    got = np.stack([a(c) for c in cols])
    np.testing.assert_allclose(got, cache.adapt(cols, covered, ctl.FRAME_S), rtol=1e-12)
    none = ctl.Adaptation(np.zeros((2, 721), bool), 0.5)
    np.testing.assert_array_equal(none(cols[0]), cols[0])  # every camera lost: unchanged


def test_summary_of_a_short_episode():
    n = 4
    arr = {"t": np.arange(n) * ctl.FRAME_S, "progress": np.array([0.0, 0.1, 0.2, 0.3]),
           "odom_pose": np.column_stack([np.arange(n) * 0.1, np.zeros(n), np.zeros(n)]),
           "arrived": np.zeros(n, bool), "clearance_static": np.array([1.0, 0.8, 0.6, 0.7]),
           "clearance_people": np.full(n, 2.0), "l0_protective": np.array([False, False, True, True]),
           "l0_warning": np.array([False, True, True, True]), "contact": np.zeros(n, bool),
           "u_goal": np.tile([0.3, 0.1], (n, 1)), "readout": np.tile([0.1, 0.0], (n, 1)),
           "dn_hz": np.full((n, 5), 3.0)}  # fmt: skip
    sec = dict.fromkeys(ctl.STAGES, 0.01) | {"wall": 0.4, "pose_err": 1e-6}
    m = ctl.summary(arr, sec, "A")
    assert m["dn_mean_hz"] == 3.0  # a core arm's rates; N6's and IL-GRU's dn_hz are not rates
    assert all("dn_mean_hz" not in ctl.summary(arr, sec, k) for k in (ctl.N6, ctl.IL_GRU))
    assert m["control_steps"] == n and m["route_progress_m"] == 0.3
    assert m["path_length_m"] == pytest.approx(0.3) and m["clearance_static_min_m"] == 0.6
    assert (m["l0_protective_steps"], m["l0_warning_steps"]) == (2, 3)
    assert m["l0_failure_t"] == pytest.approx(0.04) and not m["contact"]
    np.testing.assert_allclose(m["readout_share"], [0.25, 0.0])
    assert m["wall_s_per_robot_s"] == pytest.approx(5.0) and m["over_A1_plus_A2"] == pytest.approx(40.0)


def test_tally_splits_a_step_by_stage():
    sec = dict.fromkeys(ctl.STAGES, 0.0)
    times = {"core": 0.1, "readout": 0.01, "sampler": 0.02, "flyvis": 0.03, "currents": 0.04}
    ctl.tally(sec, times, 1.0, 0.5, 0.2)
    ctl.tally(sec, times, 1.0, 0.5, 0.2)
    assert sec["core"] == pytest.approx(0.2) and sec["render"] == 1.0 and sec["base"] == 0.4
    assert sum(sec.values()) == pytest.approx(2.0) and sec["other"] == pytest.approx(0.2)


def test_refit_recovers_a_planted_readout():
    rng = np.random.default_rng(5)
    x = rng.normal(5.0, 3.0, (2000, 20))
    w = rng.normal(size=(20, 2))
    y = (x - x.mean(0)) / x.std(0) @ w + [0.1, -0.2]
    m = ctl.refit(x, y + 0.01 * rng.normal(size=y.shape), np.repeat(np.arange(10), 200))
    assert m["lam"] <= 1.0 and m["lam"] in LAMBDAS
    np.testing.assert_allclose(m["W"], w, atol=0.01)
    np.testing.assert_allclose(m["b"], [0.1, -0.2], atol=0.01)


def test_node_sources_give_the_vpn_operator():
    from flybrain.interfaces.input_map import VpnCurrentOperator

    rng = np.random.default_rng(6)
    n_types, n_cols = 5, 721
    slot = np.repeat(np.arange(4), [721, 721, 123, 50])  # type 4 has no node: its sources stay zero
    col = np.concatenate([np.arange(721), np.arange(721), rng.permutation(721)[:123], np.arange(50)])
    a = sp.random(30, 2 * n_types * n_cols + 2 * n_types, density=0.01, random_state=7, format="csr")
    op = VpnCurrentOperator(a, np.arange(30), n_cols)
    nodes = rng.normal(size=(2, len(slot)))
    act = np.full((2, n_types, n_cols), np.nan)
    act[:, slot, col] = nodes
    m = ctl.node_sources(op, slot, col, n_types)
    np.testing.assert_allclose(a @ (m @ np.maximum(nodes, 0).ravel()), op(act), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        ctl.node_sources(op, np.zeros(2, int), np.zeros(2, int), n_types)
