"""E1 time scaling with measured latencies: the step-response arithmetic (scripts/run_time_scaling_steps.py)
and the ceiling rerun (scripts/compute_s.py --steps)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from flybrain.core.engine import SpikeEvents

REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    key = f"flybrain_scripts_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


@pytest.fixture(scope="module")
def st():
    return _load("run_time_scaling_steps")


@pytest.fixture(scope="module")
def cs():
    return _load("compute_s")


def test_half_rise_exponential(st):
    t = np.arange(0.0, 400.0, 1.0)
    tau = 10.0
    y = np.where(t > 100, 3.0 * (1 - np.exp(-(t - 100) / tau)), 0.0) + 1.0
    r = st.half_rise(t, y, 100.0, final_ms=50.0)
    assert r["baseline"] == pytest.approx(1.0)
    assert r["final_change"] == pytest.approx(3.0, rel=1e-6)
    assert r["latency_ms"] == pytest.approx(tau * np.log(2), abs=0.05)
    assert r["snr"] > 1e6


def test_half_rise_negative_step_and_interpolation(st):
    t = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    y = np.array([5.0, 5.0, 4.0, 1.0, 1.0, 1.0])  # final change -4, half at 3: between 40 and 60
    r = st.half_rise(t, y, 20.0, final_ms=20.0)
    assert r["final_change"] == pytest.approx(-4.0)
    assert r["latency_ms"] == pytest.approx(20.0 + 20.0 * (0.5 - 0.25) / (1.0 - 0.25))


def test_half_rise_final_window_is_the_last_final_ms(st):
    # 20 ms samples, final_ms 40: the last two samples (80, 100), not the one at exactly t[-1] - 40
    t = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    y = np.array([0.0, 0.0, 0.0, 7.0, 1.0, 3.0])
    r = st.half_rise(t, y, 20.0, final_ms=40.0)
    assert r["final_change"] == pytest.approx(2.0)
    assert r["snr"] == pytest.approx(2.0)  # sd of (1, 3) is 1
    # 1 ms bin centres, final_ms 3: three bins
    tc = np.arange(10) + 0.5
    assert st.half_rise(tc, np.r_[np.zeros(6), 9.0, 1.0, 2.0, 3.0], 2.0, final_ms=3.0)["final_change"] == 2.0
    # final_ms 0: the last sample alone (the half-of-peak use)
    assert st.half_rise(t, y, 20.0, final_ms=0.0)["final_change"] == pytest.approx(3.0)


def test_half_rise_hold_skips_a_blip(st):
    t = np.arange(0.0, 200.0)
    y = np.zeros_like(t)
    y[105] = 10.0  # a one-sample blip beyond half
    y[t >= 130] = 1.0
    assert st.half_rise(t, y, 100.0, final_ms=50.0, hold_ms=0.0)["latency_ms"] == pytest.approx(4.05)
    assert st.half_rise(t, y, 100.0, final_ms=50.0, hold_ms=5.0)["latency_ms"] == pytest.approx(29.5)


def test_half_rise_without_change(st):
    t = np.arange(10.0)
    r = st.half_rise(t, np.ones(10), 3.0, final_ms=2.0)
    assert r["latency_ms"] is None and r["final_change"] == 0


def test_half_rise_overshoot_counts_first_crossing(st):
    t = np.arange(0.0, 300.0)
    y = np.where(t > 50, 1.0, 0.0)
    y[(t > 50) & (t < 60)] = 0.2
    y[(t >= 60) & (t < 80)] = 3.0  # transient above the final value
    assert st.half_rise(t, y, 50.0, final_ms=50.0)["latency_ms"] == pytest.approx(9.0 + 0.3 / 2.8)


def test_boxcar_keeps_level_and_edges(st):
    y = np.full(20, 2.0)
    assert np.allclose(st.boxcar(y, 9), 2.0)
    assert np.array_equal(st.boxcar(np.arange(5.0), 1), np.arange(5.0))


def test_pooled_abs_change_and_step_currents(st):
    cur = np.array([[1.0, -1.0], [2.0, -3.0]])
    assert np.allclose(st.pooled_abs_change(cur, np.array([1.0, -1.0])), [0.0, 1.5])
    x = st.step_currents(np.zeros(3), np.ones(3), 2, 3)
    assert x.shape == (5, 3) and x.dtype == np.float32
    assert np.array_equal(x[:, 0], [0, 0, 1, 1, 1])


def test_binned_counts_by_group_row_and_step(st):
    ev = SpikeEvents(np.array([0, 1, 1, 0, 0]), np.array([0, 1, 2, 2, 1]), np.array([10, 11, 11, 9, 13]))
    labels = np.array([0, 1, -1])
    c = st.binned(ev, labels, 2, 2, 10, 4)
    assert c.shape == (2, 2, 4)
    assert c[0, 0, 0] == 1  # neuron 0, row 0, step 10
    assert c[1, 1, 1] == 1  # neuron 1, row 1, step 11
    assert c[1, 0, 3] == 1  # neuron 1, row 0, step 13
    assert c.sum() == 3  # neuron 2 unlabelled, step 9 before the start


def test_core_rows_align_the_step(st):
    grey, n = np.zeros(4, np.float32), st.FE_PRE + st.FE_STEP
    cur = {
        k: np.vstack([np.zeros((st.FE_PRE, 4)), np.full((st.FE_STEP, 4), v)]) for k, v in (("a", 1), ("b", 2))
    }
    fe_out = {"grey": grey, "cur": cur, "per_step": {k: {"target": c[-1]} for k, c in cur.items()}}
    conds, x = st.core_rows(fe_out, trials=3)
    assert conds == ["control", "core a", "chain a", "core b", "chain b"]
    assert x.shape == (st.CORE_PRE + st.CORE_STEP, 15, 4)
    assert not x[:, :3].any()  # control: grey throughout
    assert n >= st.CORE_STEP
    step = x[:, 3, 0]
    assert step[st.CORE_PRE - 1] == 0 and step[st.CORE_PRE] == 1  # stepped at the frame boundary
    chain = x[:, 6, 0]
    assert chain[st.CORE_PRE] == 0 and chain[st.CORE_PRE + 1] == 1  # held one frame


def test_median_or_none(st):
    assert st.median_or_none([None, 1.0, 3.0]) == 2.0
    assert st.median_or_none([None]) is None


def _doc(fe, core):
    return {"summary": {"L_fe_ms": {"per_step": fe},
                        "L_core_ms": {k: {"per_network": v} for k, v in core.items()}}}  # fmt: skip


def test_measured_medians_and_upper(cs):
    doc = _doc({"bright": 40.0, "dark": 50.0}, {"b": {"x": 4.0, "y": None}, "d": {"x": 6.0, "y": 10.0}})
    v = cs.measured(doc)
    assert v["median"] == {"L_fe": 45.0, "L_core": 6.0}
    assert v["upper"] == {"L_fe": 50.0, "L_core": 10.0}
    with pytest.raises(ValueError):
        cs.measured(_doc({"bright": None}, {"b": {"x": 1.0}}))


def test_latencies_reproduce_the_declared_ceiling(cs):
    if not (cs.REPO_ROOT / cs.E1_RESULTS).is_file():
        pytest.skip("E1 results not on this machine")
    row = cs.compute(40.0, 20.0)["ceiling"]["decel 1 m/s2, link 20 ms, hold 20 ms"]
    assert row["budget_ms"] == {1: 204.0, 3: 54.7, 10: 2.4}  # docs/decisions/wp1-time-scaling.md
    assert row["admissible"] == [1] and row["registered"] == 1
    res = cs.compute(30.0, 5.0)
    assert res["declared_L_fe_plus_L_core_ms"] == 35.0
    assert res["ceiling"]["decel 1 m/s2, link 20 ms, hold 20 ms"]["admissible"] == [1, 3]
    assert cs.inputs(30.0, 5.0)["L_fe_ms"] == 30.0
    assert cs.inputs() == cs.inputs(cs.L_FE_MS, cs.L_CORE_MS)


def test_core_latencies_pair_with_the_control(st):
    trials, n = 4, (st.CORE_PRE + st.CORE_STEP) * 20
    onset = st.CORE_PRE * 20
    rng = np.random.default_rng(1)
    common = rng.poisson(5.0, (trials, n)).astype(float)  # shared fluctuation, cancels in the pair
    step = common.copy()
    step[:, onset + 6 :] += 2.0
    c = np.stack([np.concatenate([common, step]), np.concatenate([common, step])])  # 2 pools
    out = st.core_latencies(c, ["control", "core x"], trials, (1, 1))
    r = out["core x | DN pool"]
    assert r["baseline"] == 0.0
    assert r["final_change"] == pytest.approx(2000.0)
    assert 2.0 < r["latency_ms"] < 10.0
    assert r["boot_p5_p95_ms"][0] <= r["latency_ms"] <= r["boot_p5_p95_ms"][1]
    assert "control | DN pool" not in out
