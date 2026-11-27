"""torch_csr against brian2_reference at dt 0.1 and 1 ms (docs/04 E1, docs/06 section 5).

Two fixtures: the committed male-cns v1.0 subgraph (tests/fixtures/malecns_v1.0_subgraph) under the
docs/06 default constant-current drive, which also pins the pre x post orientation between the loaders
and the engines, and the seeded synthetic graph (tests/fixtures/synthetic_graph.py) under Poisson drive.

Criteria from the docs/04 E1 table: rate correlation r >= 0.95 and at least 90% of active neurons within
max(2 Hz, 0.2 x rate). Run with ``-s`` to see the parity and qRTF lines.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("brian2")

from flybrain.connectome.fixture import FIXTURE_DIR, FIXTURE_MANIFEST
from flybrain.connectome.malecns import load_malecns
from flybrain.core.brian2_reference import Brian2ReferenceEngine
from flybrain.core.engine import Engine, SpikeEvents
from flybrain.core.parity import rate_parity
from flybrain.core.torch_csr import TorchCSREngine

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_graph.py"
TRIALS, T_MS = 20, 1000.0


def _load_fixture_module():
    name = "flybrain_tests_synthetic_graph"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _FIXTURE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def graph():
    return _load_fixture_module().make_synthetic_graph()


def _run(cls: type[Engine], graph, dt: float, seed: int, *, drive: str = "poisson", **kw) -> Engine:
    e = cls.from_graph(graph.weights, dt_ms=dt, batch=TRIALS, seed=seed, **kw)
    if drive == "poisson":
        e.set_input(poisson_rate_hz=graph.poisson_rates(e.params.r_poi_hz))
    else:
        rng = np.random.default_rng(3)
        e.set_input(current_mv=rng.uniform(4.0, 12.0, size=(TRIALS, graph.n_neurons)))
    e.step(round(T_MS / dt))
    return e


def _report(label: str, ref: Engine, test: Engine):
    res = rate_parity(ref.rates_hz(), test.rates_hz())
    print(f"\n[E1 parity] {label}: {res.summary()}; qRTF ref {ref.qrtf():.3f}, test {test.qrtf():.3f}")
    return res


@pytest.fixture(scope="module")
def ref_poisson(graph):
    return _run(Brian2ReferenceEngine, graph, 0.1, seed=1)


@pytest.fixture(scope="module")
def ref_current(graph):
    return _run(Brian2ReferenceEngine, graph, 0.1, seed=1, drive="current")


def test_fixture_is_seeded_and_active(graph, ref_poisson):
    again = _load_fixture_module().make_synthetic_graph()
    assert (graph.weights != again.weights).nnz == 0
    rates = ref_poisson.rates_hz().mean(axis=0)
    assert 200 <= graph.n_neurons <= 500
    assert (rates >= 1.0).sum() >= 0.5 * graph.n_neurons  # enough active neurons for a meaningful test
    assert rates.max() < 300.0  # no runaway


@pytest.mark.parametrize("dt", [0.1, 0.4, 1.0])
@pytest.mark.parametrize("refractory_free", [False, True], ids=["refractory", "refractory_free"])
def test_spike_for_spike(graph, dt, refractory_free):
    """Shared input events, float64, Brian2 slot order: torch_csr reproduces every Brian2 spike.

    With ``refractory_free`` the input neurons get a negligible Poisson rate, which marks them as
    Poisson targets with a zero refractory period (Shiu model.py line 92) without drawing any event,
    so the path where a kick lands in a target's own spike step is compared spike for spike. dt 0.4 ms
    checks the refractory period floor (5 steps, as Brian2) away from the registered dt values.
    """
    n_steps = round(300.0 / dt)
    rng = np.random.default_rng(5)
    s, b, i = np.nonzero(rng.random((n_steps, 2, graph.input_idx.size)) < 150.0 * dt / 1000.0)
    ev = SpikeEvents(b, graph.input_idx[i], s)
    spikes = {}
    for cls, kw in ((Brian2ReferenceEngine, {}), (TorchCSREngine, {"dtype": torch.float64})):
        e = cls.from_graph(graph.weights, dt_ms=dt, batch=2, seed=0, **kw)
        if refractory_free:
            rate = np.zeros(graph.n_neurons)
            rate[graph.input_idx] = 1e-9
            e.set_input(poisson_rate_hz=rate)
        e.set_input(input_spikes=ev)
        e.step(n_steps)
        x = e.spike_events()
        spikes[cls.name] = set(zip(x.trial.tolist(), x.neuron.tolist(), x.step.tolist(), strict=True))
    ref, test = spikes["brian2_reference"], spikes["torch_csr"]
    print(
        f"\n[E1 exact] dt {dt} ms, refractory_free={refractory_free}: {len(ref)} Brian2 spikes,"
        f" {len(test)} torch spikes, {len(ref & test)} identical"
    )
    assert len(ref) > 1000
    assert ref == test


@pytest.mark.slow
def test_brian2_seed_spread(graph, ref_poisson):
    """Noise floor: two Brian2 runs at dt 0.1 ms with different seeds."""
    assert _report(
        "brian2 0.1 ms seed 1 vs seed 3", ref_poisson, _run(Brian2ReferenceEngine, graph, 0.1, 3)
    ).passed


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rate_parity_dt_01(graph, ref_poisson, dtype):
    test = _run(TorchCSREngine, graph, 0.1, seed=7, dtype=dtype)
    assert _report(f"torch 0.1 ms {dtype} vs brian2 0.1 ms, Poisson", ref_poisson, test).passed


@pytest.mark.slow
def test_rate_parity_dt_1(graph, ref_poisson):
    """dt parity at 1 ms (delay and refractory period 2 steps) with input kept in the spike step."""
    test = _run(TorchCSREngine, graph, 1.0, seed=7, input_order="after_reset")
    assert _report("torch 1 ms after_reset vs brian2 0.1 ms, Poisson", ref_poisson, test).passed


@pytest.mark.slow
def test_dt_1_with_brian2_order_is_reported(graph, ref_poisson):
    """Informational: Shiu's own slot order at 1 ms drops ~15% of Poisson kicks (no assertion on pass)."""
    test = _run(TorchCSREngine, graph, 1.0, seed=7, input_order="brian2")
    res = _report("torch 1 ms brian2-order vs brian2 0.1 ms, Poisson", ref_poisson, test)
    b2_1ms = _run(Brian2ReferenceEngine, graph, 1.0, seed=2)
    res_b2 = _report("brian2 1 ms vs brian2 0.1 ms, Poisson", ref_poisson, b2_1ms)
    assert res.r_active >= 0.95 and res_b2.r_active >= 0.95


@pytest.mark.slow
@pytest.mark.parametrize("order", ["brian2", "after_reset"])
def test_rate_parity_dt_1_constant_current(graph, ref_current, order):
    test = _run(TorchCSREngine, graph, 1.0, seed=7, drive="current", input_order=order)
    assert _report(f"torch 1 ms {order} vs brian2 0.1 ms, constant current", ref_current, test).passed


def test_brian2_engine_api(graph):
    e = Brian2ReferenceEngine.from_graph(graph.weights, batch=2, seed=4)
    assert e.dt_ms == 0.1
    e.set_input(current_mv=np.full(graph.n_neurons, 20.0))
    e.step(100)
    e.reset_recording()
    assert e.spike_counts().sum() == 0
    e.step(200)
    assert e.t_ms == pytest.approx(30.0) and e.recorded_ms == pytest.approx(20.0)
    ev = e.spike_events()
    assert len(ev) == e.spike_counts().sum() > 0
    assert ev.step.min() >= 100
    assert e.qrtf() > 0


# --- committed male-cns v1.0 fixture, docs/06 default constant-current drive -----------------------

MALECNS_TRIALS = 10


@pytest.fixture(scope="module")
def malecns_graph():
    return load_malecns(FIXTURE_DIR, manifest=FIXTURE_MANIFEST, verify=True)


@pytest.fixture(scope="module")
def malecns_current(malecns_graph):
    rng = np.random.default_rng(3)
    return rng.uniform(4.0, 12.0, size=(MALECNS_TRIALS, malecns_graph.n_neurons))


def _run_malecns(cls: type[Engine], weights, current, dt: float, **kw) -> Engine:
    e = cls.from_graph(weights, dt_ms=dt, batch=MALECNS_TRIALS, seed=1, **kw)
    e.set_input(current_mv=current)
    e.step(round(T_MS / dt))
    return e


@pytest.fixture(scope="module")
def malecns_ref(malecns_graph, malecns_current):
    # The graph object itself: the engine reads it as to_csr(orientation="pre_post").
    return _run_malecns(Brian2ReferenceEngine, malecns_graph, malecns_current, 0.1)


def test_malecns_fixture_reference_is_active(malecns_graph, malecns_ref):
    rates = malecns_ref.rates_hz().mean(axis=0)
    assert (rates >= 1.0).sum() >= 0.5 * malecns_graph.n_neurons
    assert rates.max() < 300.0


@pytest.mark.slow
@pytest.mark.parametrize(
    ("dt", "order"),
    [(0.1, "brian2"), (1.0, "brian2"), (1.0, "after_reset")],
    ids=["0.1", "1-brian2", "1-after"],
)
def test_malecns_fixture_parity(malecns_graph, malecns_current, malecns_ref, dt, order):
    """docs/06 section 5 parity tier: torch_csr on CPU against brian2_reference on the fixture."""
    w = malecns_graph.to_csr()  # default orientation must be the engines' pre x post
    test = _run_malecns(TorchCSREngine, w, malecns_current, dt, input_order=order)
    assert _report(
        f"male-cns fixture torch {dt} ms {order} vs brian2 0.1 ms, constant current", malecns_ref, test
    ).passed


@pytest.mark.slow
def test_malecns_fixture_transposed_fails(malecns_graph, malecns_current, malecns_ref):
    """Negative control: the post x pre matrix (a silently transposed connectome) must fail parity."""
    w = malecns_graph.to_csr(orientation="post_pre")
    test = _run_malecns(TorchCSREngine, w, malecns_current, 0.1)
    assert not _report("male-cns fixture torch 0.1 ms TRANSPOSED vs brian2 0.1 ms", malecns_ref, test).passed
