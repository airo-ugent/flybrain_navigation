"""Throughput options of the core (docs/04 E1 item 5): the sync-free torch CSR step and the rate shadow."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.integrate as si
import torch

from flybrain.core.engine import SpikeEvents, as_signed_csr
from flybrain.core.params import LIFParams
from flybrain.core.parity import rate_parity
from flybrain.core.rate_shadow import ALPHA, RateShadow, erfcx, siegert
from flybrain.core.torch_csr import SyncFreeCSREngine, TorchCSREngine

P = LIFParams()
_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_graph.py"


@pytest.fixture(scope="module")
def graph():
    spec = importlib.util.spec_from_file_location("flybrain_tests_synthetic_graph", _FIXTURE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.make_synthetic_graph()


def _events(graph, dt: float, n_steps: int, batch: int = 2) -> SpikeEvents:
    rng = np.random.default_rng(5)
    s, b, i = np.nonzero(rng.random((n_steps, batch, graph.input_idx.size)) < 150.0 * dt / 1000.0)
    return SpikeEvents(b, graph.input_idx[i], s)


def _spikes(e) -> set:
    x = e.spike_events()
    return set(zip(x.trial.tolist(), x.neuron.tolist(), x.step.tolist(), strict=True))


def _run(cls, graph, dt, n_steps, device="cpu", **kw):
    e = cls.from_graph(graph.weights, dt_ms=dt, batch=2, seed=0, dtype=torch.float64, device=device, **kw)
    e.set_input(current_mv=np.full(graph.n_neurons, 1.0), input_spikes=_events(graph, dt, n_steps))
    e.step(13)
    e.reset_recording()
    e.step(n_steps - 18)
    e.step(5)
    return e


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_syncfree_matches_torch_csr_spike_for_spike(graph, dt):
    """Same events, float64: every spike of the default engine, with read-backs inside chunks."""
    n = round(300.0 / dt)
    ref = _run(TorchCSREngine, graph, dt, n)
    test = _run(SyncFreeCSREngine, graph, dt, n, chunk_steps=7, max_spikes=600, max_edges=20000)
    assert len(_spikes(ref)) > 1000
    assert _spikes(ref) == _spikes(test)
    assert (ref.spike_counts() == test.spike_counts()).all()


def test_syncfree_refractory_free_matches_torch_csr(graph):
    """``refractory_free`` (Shiu's Poisson targets, model.py line 92) is the default engine's zero refractory
    period on those neurons, spike for spike; set at construction, so a captured graph sees it."""
    free = graph.input_idx[::2]
    ref = TorchCSREngine.from_graph(graph.weights, dt_ms=0.1, batch=2, seed=0, dtype=torch.float64)
    ref._ref[:, torch.as_tensor(free)] = 0
    test = SyncFreeCSREngine.from_graph(
        graph.weights, dt_ms=0.1, batch=2, seed=0, dtype=torch.float64, refractory_free=free,
        chunk_steps=7, max_spikes=600, max_edges=20000,
    )  # fmt: skip
    assert (test._ref32[:, free] == 0).all() and (test._ref32[:, graph.input_idx[1::2]] > 0).all()
    for e in (ref, test):
        e.set_input(current_mv=np.full(graph.n_neurons, 1.0), input_spikes=_events(graph, 0.1, 3000))
        e.step(3000)
    assert _spikes(ref) == _spikes(test) and len(_spikes(ref)) > 1000


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kw", [{"cuda_graph": True}, {"cuda_graph": True, "compile_step": True}])
def test_syncfree_cuda_graph_matches_eager(graph, kw):
    n = 3000
    ref = _run(SyncFreeCSREngine, graph, 0.1, n, device="cuda", max_spikes=600, max_edges=20000)
    test = _run(SyncFreeCSREngine, graph, 0.1, n, device="cuda", max_spikes=600, max_edges=20000, **kw)
    assert test._graph is not None
    assert _spikes(ref) == _spikes(test)


def test_syncfree_capacity_and_drive_checks(graph):
    e = SyncFreeCSREngine.from_graph(graph.weights, dt_ms=1.0, batch=2, max_spikes=4, chunk_steps=10)
    e.set_input(current_mv=np.full(graph.n_neurons, 20.0))
    with pytest.raises(RuntimeError, match="capacity"):
        e.step(10)
    with pytest.raises(NotImplementedError):
        e.set_input(poisson_rate_hz=np.ones(graph.n_neurons))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_weights_keep_dt_parity(graph, dtype):
    """Weights stored in half precision (v and g in float32) against float32 weights, 20 trials."""
    rates = []
    for wd in (None, dtype):
        e = SyncFreeCSREngine.from_graph(graph.weights, dt_ms=1.0, batch=20, seed=0, weight_dtype=wd)
        e.set_input(input_spikes=_events(graph, 1.0, 1000, batch=20))
        e.step(1000)
        rates.append(e.rates_hz())
    assert rate_parity(*rates).passed


def test_erfcx():
    z = torch.linspace(-9.0, 40.0, 5001, dtype=torch.float64)
    assert torch.allclose(erfcx(z), torch.special.erfcx(z), rtol=1e-6)
    assert torch.allclose(erfcx(z.float()), torch.special.erfcx(z.float()), rtol=1e-5)


@pytest.mark.parametrize(("mu", "sigma"), [(-50.0, 3.0), (-46.0, 2.0), (-40.0, 1.0), (-60.0, 2.0)])
def test_siegert_matches_quadrature(mu, sigma):
    shift = 0.5 * ALPHA * math.sqrt(P.tau_ms / P.t_mbr_ms)
    integral = si.quad(
        lambda u: math.exp(u * u) * math.erfc(-u),
        (P.v_rst_mv - mu) / sigma + shift,
        (P.v_th_mv - mu) / sigma + shift,
    )[0]
    ref = 1.0 / (P.t_rfc_ms / 1000.0 + P.t_mbr_ms / 1000.0 * math.sqrt(math.pi) * integral)
    for dtype, rel in ((torch.float64, 1e-6), (torch.float32, 1e-4)):
        got = float(siegert(torch.tensor([mu], dtype=dtype), torch.tensor([sigma], dtype=dtype), P)[0])
        assert got == pytest.approx(ref, rel=rel)


def test_shadow_isolated_neuron_is_the_lif_rate():
    """No input noise: the deterministic LIF rate 1 / (t_ref + t_m ln((I - 0) / (I - 7 mV))); silent below."""
    w = as_signed_csr(np.zeros((2, 2)))
    rs = RateShadow(w, P)
    rs.set_input(current_mv=np.array([10.0, 5.0]))
    rs.step(100)
    want = 1000.0 / (P.t_rfc_ms + P.t_mbr_ms * math.log(10.0 / 3.0))
    assert rs.rates_hz()[0, 0] == pytest.approx(want, rel=1e-3)
    assert rs.rates_hz()[0, 1] == 0.0


def test_shadow_tracks_the_spiking_engine(graph):
    """Regression guard (not the docs/04 criterion): heterogeneous current on the synthetic graph."""
    cur = np.random.default_rng(3).uniform(4.0, 12.0, size=(4, graph.n_neurons))
    e = TorchCSREngine.from_graph(graph.weights, dt_ms=1.0, batch=4, seed=1)
    e.set_input(current_mv=cur)
    e.step(2000)
    rs = RateShadow(as_signed_csr(graph.weights), P, batch=4)
    rs.set_input(current_mv=cur)
    rs.step(100)
    res = rate_parity(e.rates_hz(), rs.rates_hz())
    print(f"\n[shadow] synthetic graph, current: {res.summary()}")
    assert res.r_active >= 0.9
