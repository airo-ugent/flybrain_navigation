"""The male-cns core at an operating point and the regime check (docs/04 E1 item 4, docs/05 4.1)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from flybrain.connectome import malecns
from flybrain.connectome.fixture import FIXTURE_DIR, FIXTURE_MANIFEST
from flybrain.core.operating_point import (
    connectome_weights,
    core_neurons,
    drive_targets,
    edge_list_weights,
    fixed_core_edges,
    poisson_events,
    run_point,
)
from flybrain.core.regime_check import best_point, echo_state, point_summary, spectral_radius
from flybrain.ladder.source import Source
from tests.fixtures.synthetic_graph import make_synthetic_graph

BAND = (0.5, 5.0)


@pytest.fixture(scope="module")
def graph():
    return malecns.load_malecns(FIXTURE_DIR, manifest=FIXTURE_MANIFEST)


def test_core_excludes_optic_lobe_and_flyvis_types(graph):
    core = core_neurons(graph)
    assert 0 < len(core) <= graph.n_neurons
    assert not core["superclass"].isin(["ol_intrinsic", "ol_sensory"]).any()
    assert not core["type"].isin(["TmY14", "T4a", "Mi1", "R1-R6"]).any()
    back = graph.neurons["neuron_id"].to_numpy()[core["graph_index"].to_numpy()]
    assert np.array_equal(back, core["neuron_id"].to_numpy())


def test_connectome_weights_are_core_edges(graph):
    core = core_neurons(graph)
    w = connectome_weights(graph, core)
    in_core = np.zeros(graph.n_neurons, dtype=bool)
    in_core[core["graph_index"]] = True
    e = graph.edges[in_core[graph.edges["pre"]] & in_core[graph.edges["post"]]]
    assert w.shape == (len(core), len(core))
    assert w.nnz == len(e)
    assert w.sum() == e["weight"].sum()


def test_edge_list_round_trip(graph):
    core = core_neurons(graph)
    w = connectome_weights(graph, core).tocoo()
    ids = core["neuron_id"].to_numpy()
    edges = pd.DataFrame({"pre": ids[w.row], "post": ids[w.col], "weight": w.data})
    assert (edge_list_weights(edges, core) != w.tocsr()).nnz == 0
    with pytest.raises(ValueError, match="outside the core"):
        edge_list_weights(pd.DataFrame({"pre": [1], "post": [ids[0]], "weight": [3.0]}), core)


def test_fixed_core_edges_drop_rewirable_and_non_core():
    neurons = pd.DataFrame({"neuron_id": [10, 20, 30], "sign": [1, -1, 1], "core": [True, True, False]})
    src = Source(
        neurons,
        pre=np.array([0, 0, 1, 1]),
        post=np.array([1, 2, 0, 1]),
        count=np.array([5, 6, 7, 8]),
        rewirable=np.array([False, False, False, True]),
        hashes={},
    )
    fixed = fixed_core_edges(src)
    assert fixed.to_dict("list") == {"pre": [10, 20], "post": [20, 10], "weight": [5, -7]}


def test_drive_sets_the_isolated_rate():
    """No weights: drive 7.7 mV gives the analytic tonic rate, 7 mV or less gives silence."""
    w = sp.csr_matrix((50, 50))
    rates, q = run_point(w, 0.275, 7.7, dt_ms=0.1, warmup_ms=300.0, record_ms=1000.0)
    expect = 1000.0 / (20.0 * math.log(7.7 / 0.7) + 2.2)
    assert np.allclose(rates, expect, atol=1.5) and q > 0
    rates, _ = run_point(w, 0.275, 6.9, dt_ms=1.0, warmup_ms=0.0, record_ms=200.0)
    assert not rates.any()


def test_point_summary_counts_superclasses_and_fast_neurons():
    sc = pd.Series(["a", "a", "b", "b_tbc", "c"])
    s = point_summary(np.array([1.0, 3.0, 0.1, 2.0, 150.0]), sc, BAND)
    assert (s["n_in_band"], s["n_superclasses"]) == (2, 4)
    assert s["frac_in_band_folded"] == pytest.approx(2 / 3)  # b and b_tbc merge: mean 1.05 Hz, in band
    assert s["frac_above_100hz"] == pytest.approx(0.2)
    assert not s["passes"]
    assert point_summary(np.array([1.0, 1.0, 1.0, 1.0, 1.0]), sc, BAND)["passes"]


def test_best_point_prefers_calm_then_lower_gain():
    pts = [
        {"gain_mv": 0.5, "drive": 8.0, "frac_in_band": 0.9, "frac_above_100hz": 0.05},
        {"gain_mv": 0.5, "drive": 7.5, "frac_in_band": 0.6, "frac_above_100hz": 0.0},
        {"gain_mv": 0.2, "drive": 9.0, "frac_in_band": 0.6, "frac_above_100hz": 0.0},
    ]
    assert best_point(pts) is pts[2]
    assert best_point(pts[:1]) is pts[0]


def test_spectral_radius_matches_dense_eigenvalues():
    rng = np.random.default_rng(1)
    a = sp.random(200, 200, density=0.05, random_state=2, data_rvs=rng.standard_normal).tocsr()
    assert spectral_radius(a, 2000) == pytest.approx(np.abs(np.linalg.eigvals(a.toarray())).max(), rel=0.02)
    rot = sp.csr_matrix(3.0 * np.array([[0.0, -1.0], [1.0, 0.0]]))  # eigenvalues +-3i
    assert spectral_radius(rot) == pytest.approx(3.0)


def test_echo_state_silent_passes_and_tonic_fails():
    g = make_synthetic_graph()
    dn = np.arange(30, 60)
    silent = echo_state(g.weights, 0.275, 6.0, dn, dt_ms=1.0, run_ms=300.0, window_ms=100.0)
    assert silent["passes"] and silent["settle_ms"] == 0.0
    free = sp.csr_matrix(g.weights.shape)
    tonic = echo_state(free, 0.275, 8.0, dn, dt_ms=1.0, run_ms=300.0, window_ms=100.0)
    assert not tonic["passes"] and tonic["rms"].shape == (300,)


def test_drive_targets_afferents_only_for_afferent_drive():
    sc = pd.Series(["cb_sensory", "vnc_sensory_tbc", "sensory_ascending", "cb_intrinsic", None])
    assert drive_targets("afferent", sc).tolist() == [True, True, True, False, False]
    assert drive_targets("poisson", sc).all() and drive_targets("constant", sc).all()
    with pytest.raises(ValueError, match="unknown drive"):
        drive_targets("noise", sc)


def test_poisson_events_shared_by_trials_and_at_rate():
    targets = np.zeros(400, dtype=bool)
    targets[::2] = True
    ev = poisson_events(targets, 20.0, 1000, dt_ms=1.0, batch=2, seed=3)
    t0, t1 = ev.trial == 0, ev.trial == 1
    assert np.array_equal(ev.neuron[t0], ev.neuron[t1]) and np.array_equal(ev.step[t0], ev.step[t1])
    assert targets[ev.neuron].all()
    assert t0.sum() / (200 * 1.0) == pytest.approx(20.0, rel=0.05)  # 200 targets, 1 s


def test_poisson_drive_fires_targets_at_the_rate():
    """No weights: every kick fires its target (Shiu weight), so rates follow the Poisson rate; the
    afferent drive leaves every other neuron silent."""
    w = sp.csr_matrix((400, 400))
    rates, _ = run_point(w, 0.06875, 20.0, dt_ms=1.0, warmup_ms=0.0, record_ms=2000.0, drive="poisson")
    assert rates.mean() == pytest.approx(20.0 * (1 - 0.02), rel=0.05)  # minus kicks in refractory steps
    targets = np.arange(400) < 100
    rates, _ = run_point(
        w, 0.275, 20.0, dt_ms=1.0, warmup_ms=0.0, record_ms=1000.0, drive="afferent", targets=targets
    )
    assert rates[targets].mean() > 15.0 and not rates[~targets].any()


def test_echo_state_under_shared_poisson_events_converges():
    """No weights, the same kicks in both trials: once every neuron has fired, the trials agree."""
    w = sp.csr_matrix((60, 60))
    dn = np.arange(30, 60)
    e = echo_state(w, 0.275, 50.0, dn, dt_ms=1.0, run_ms=600.0, window_ms=300.0, drive="poisson")
    assert e["passes"] and e["rms_final"] == 0.0 and type(e["settle_ms"]) is float  # YAML-safe


@pytest.mark.parametrize("name", ["regime_check.yaml", "regime_check_fallback.yaml", "regime_check_19.yaml"])
def test_each_grid_config_loads_and_gives_its_drives(name):
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "run_regime_check.py"
    spec = importlib.util.spec_from_file_location("run_regime_check", script)
    rc = sys.modules.setdefault(spec.name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(rc)
    drives = rc.load_config("grid", root / "experiments" / "E1_engine_gate" / name).drives()
    assert drives and all(len(v) > 0 for v in drives.values())
