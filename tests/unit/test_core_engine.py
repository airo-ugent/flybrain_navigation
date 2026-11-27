"""Unit tests for the core engine API, the Shiu parameters and the torch CSR engine (docs/04 E1)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from flybrain.core.engine import SpikeEvents, as_signed_csr, qrtf
from flybrain.core.params import SHIU_DT_MS, LIFParams, refractory_steps_for, steps_for
from flybrain.core.parity import rate_parity
from flybrain.core.torch_csr import TorchCSREngine

P = LIFParams()


def test_shiu_parameter_values():
    # model.py at commit 91bdd1e7, lines 22 to 41
    assert (P.v_0_mv, P.v_rst_mv, P.v_th_mv) == (-52.0, -52.0, -45.0)
    assert (P.t_mbr_ms, P.tau_ms, P.t_rfc_ms, P.t_dly_ms) == (20.0, 5.0, 2.2, 1.8)
    assert (P.w_syn_mv, P.r_poi_hz, P.f_poi) == (0.275, 150.0, 250.0)
    assert P.w_poisson_mv == pytest.approx(68.75)
    assert SHIU_DT_MS == 0.1


@pytest.mark.parametrize(
    ("dt", "delay", "refractory"), [(0.1, 18, 22), (1.0, 2, 2), (0.5, 4, 4), (0.4, 5, 5), (0.25, 7, 8)]
)
def test_steps_rounding(dt, delay, refractory):
    """Delay rounded half up, refractory period floored with a 1e-3 fudge, both as in Brian2.

    The refractory floor differs from rounding at 0.4 ms (5, not 6) and 0.25 ms (8, not 9).
    """
    assert steps_for(P.t_dly_ms, dt) == delay
    assert refractory_steps_for(P.t_rfc_ms, dt) == refractory
    e = TorchCSREngine.from_graph(sp.csr_matrix((2, 2)), dt_ms=dt)
    assert (e.delay_steps, e.refractory_steps) == (delay, refractory)


def test_as_signed_csr_validates():
    w = as_signed_csr(np.array([[0, 2], [-3, 0]]))
    assert w.nnz == 2 and w.shape == (2, 2)
    with pytest.raises(ValueError):
        as_signed_csr(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        as_signed_csr(np.array([[0, np.nan], [0, 0]]))


def test_qrtf():
    assert qrtf(0.5, 1000.0) == pytest.approx(0.5)
    assert qrtf(0.5, 1000.0, s=5.0) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        qrtf(1.0, 0.0)


def test_subthreshold_current_matches_closed_form():
    dt, i_mv = 0.1, 5.0
    e = TorchCSREngine.from_graph(sp.csr_matrix((1, 1)), dt_ms=dt, dtype=torch.float64)
    e.set_input(current_mv=np.array([i_mv]))
    e.step(500)
    t = 500 * dt
    expected = P.v_0_mv + i_mv * (1 - math.exp(-t / P.t_mbr_ms))
    assert float(e.v[0, 0]) == pytest.approx(expected, abs=1e-9)
    assert e.spike_counts().sum() == 0


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_delay_and_psp_shape(dt):
    """A spike of neuron 0 reaches neuron 1 after the rounded delay; the PSP follows the exact kernel."""
    w = sp.csr_matrix(np.array([[0.0, 10.0], [0.0, 0.0]]))
    e = TorchCSREngine.from_graph(w, dt_ms=dt, dtype=torch.float64)
    e.set_input(input_spikes=SpikeEvents(np.array([0]), np.array([0]), np.array([0])))
    g_trace, v_trace = [], []
    for _ in range(40):
        e.step(1)
        g_trace.append(float(e.g[0, 1]))
        v_trace.append(float(e.v[0, 1]))
    ev = e.spike_events()
    assert list(zip(ev.neuron.tolist(), ev.step.tolist(), strict=True)) == [(0, 1)]
    first = next(i for i, g in enumerate(g_trace) if g != 0.0)
    assert first == 1 + e.delay_steps  # spike at step 1, delivered at step 1 + delay
    jump = 10.0 * P.w_syn_mv
    assert g_trace[first] == pytest.approx(jump)
    k = 5  # steps after delivery
    t = k * dt
    c = P.tau_ms / (P.tau_ms - P.t_mbr_ms)
    expected_v = P.v_0_mv + jump * c * (math.exp(-t / P.tau_ms) - math.exp(-t / P.t_mbr_ms))
    assert v_trace[first + k] == pytest.approx(expected_v, abs=1e-12)


def test_refractory_period_and_dropped_input():
    """Strong current: inter-spike interval is the refractory period plus one step; kicks there are lost."""
    dt = 0.1
    e = TorchCSREngine.from_graph(sp.csr_matrix((1, 1)), dt_ms=dt, dtype=torch.float64)
    e.set_input(current_mv=np.array([1000.0]))
    e.step(200)
    isi = np.diff(e.spike_events().step)
    assert set(isi.tolist()) == {e.refractory_steps + 1}

    e2 = TorchCSREngine.from_graph(sp.csr_matrix((1, 1)), dt_ms=dt, dtype=torch.float64)
    e2.set_input(input_spikes=SpikeEvents(np.zeros(2, int), np.zeros(2, int), np.array([0, 10])))
    e2.step(60)
    assert e2.spike_events().step.tolist() == [1]  # the kick at step 10 falls in the refractory period


def test_input_order_spike_step():
    """A refractory-free Poisson-style target loses a kick in its spike step only with Brian2's order."""
    ev = SpikeEvents(np.zeros(2, int), np.zeros(2, int), np.array([0, 1]))
    out = {}
    for order in ("brian2", "after_reset"):
        e = TorchCSREngine.from_graph(sp.csr_matrix((1, 1)), dt_ms=1.0, input_order=order)
        e.set_input(poisson_rate_hz=np.array([1e-12]))  # marks neuron 0 as a refractory-free target
        e.set_input(input_spikes=ev)
        e.step(10)
        out[order] = e.spike_events().step.tolist()
    assert out == {"brian2": [1], "after_reset": [1, 2]}


def test_poisson_rate_and_determinism():
    w = sp.csr_matrix((50, 50))
    rates = np.full(50, 40.0)
    runs = []
    for _ in range(2):
        e = TorchCSREngine.from_graph(w, dt_ms=1.0, batch=4, seed=11, input_order="after_reset")
        e.set_input(poisson_rate_hz=rates)
        e.step(2000)
        runs.append(e.spike_counts())
    np.testing.assert_array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0][0], runs[0][1])  # trials draw independently
    mean = runs[0].sum() / (50 * 4 * 2.0)
    assert mean == pytest.approx(40.0, rel=0.05)


def test_recording_window_and_validation():
    e = TorchCSREngine.from_graph(sp.csr_matrix((3, 3)), dt_ms=1.0, batch=2)
    e.set_input(current_mv=np.full(3, 1000.0))
    e.step(10)
    e.reset_recording()
    assert e.spike_counts().sum() == 0
    e.step(30)
    assert e.recorded_ms == 30.0 and e.t_ms == 40.0
    assert e.rates_hz().shape == (2, 3)
    assert np.all(e.spike_events().step >= 10)
    assert e.qrtf() > 0 and e.qrtf(window=True) > 0
    with pytest.raises(ValueError):
        e.set_input(poisson_rate_hz=np.full(4, 1.0))
    with pytest.raises(ValueError):
        e.set_input(poisson_rate_hz=np.full(3, 2000.0))
    with pytest.raises(ValueError):
        e.set_input(input_spikes=SpikeEvents(np.array([2]), np.array([0]), np.array([0])))
    with pytest.raises(ValueError):
        TorchCSREngine.from_graph(sp.csr_matrix((3, 3)), dt_ms=4.0)  # the 1.8 ms delay rounds to 0 steps
    with pytest.raises(ValueError):
        TorchCSREngine.from_graph(sp.csr_matrix((3, 3)), dt_ms=1.0, input_order="other")


def test_rate_parity_metric():
    ref = np.array([0.0, 10.0, 50.0, 100.0, 0.5])
    test = np.array([0.0, 11.5, 58.0, 125.0, 0.2])
    res = rate_parity(ref, test)
    assert res.n_active == 3  # the 0.5 Hz neuron is below active_hz in both
    assert res.n_within == 2  # 100 vs 125 exceeds max(2, 20)
    assert not res.passed
    assert rate_parity(ref, ref).passed
    two_d = rate_parity(np.vstack([ref, ref]), np.vstack([test, test]))
    assert two_d.n_within == res.n_within
