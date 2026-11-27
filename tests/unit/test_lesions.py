"""Lesions for H3 (flybrain/ladder/lesion.py) and the E5 statistics (analysis/dissociation.py), on
synthetic data with known answers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from analysis import dissociation as ds
from analysis.rank_test import rank_p
from flybrain.ladder import lesion, rewire
from tests.invariance.test_ladder import synthetic_source


def test_silence_zeroes_outgoing_weights_only():
    w = sp.csr_matrix(np.array([[0, 2, -1], [3, 0, 4], [0, -5, 0]], dtype=float))
    m = np.array([False, True, False])
    out = lesion.silence(w, m)
    assert out[1].nnz == 0 and out.nnz == w.nnz - 2
    assert np.array_equal(out.toarray()[[0, 2]], w.toarray()[[0, 2]])  # edges onto neuron 1 stay


def test_mask_and_its_hash():
    types = pd.Series(["LC4", None, "LPLC2", "LC4", "HSE"])
    m = lesion.mask(types, ["LC4", "LPLC2"])
    assert m.tolist() == [True, False, True, True, False]
    ids = np.array([50, 40, 30, 20, 10])
    assert lesion.mask_sha256(ids, m) == lesion.mask_sha256(ids[::-1], m[::-1])  # order-free
    assert lesion.mask_sha256(ids, m) != lesion.mask_sha256(ids, ~m)
    with pytest.raises(ValueError, match="LC16"):
        lesion.mask(types, ["LC16"])


def test_stored_instance_round_trips_to_source_indices():
    src = synthetic_source()
    inst = rewire.generate(src, "N1", 0)
    ids = src.neurons["neuron_id"].to_numpy()
    table = pd.DataFrame({"pre": ids[inst.pre], "post": ids[inst.post], "count": inst.count,
                          "weight": inst.weight})  # fmt: skip
    back = lesion.stored(src, {"rung": "N1", "seed": 0}, table)
    assert np.array_equal(back.pre, inst.pre) and np.array_equal(back.post, inst.post)
    pd.testing.assert_frame_equal(lesion.vpn_types(src, back), lesion.vpn_types(src, inst))


def test_impairment_and_floored_z():
    assert ds.impairment(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == 0.5
    assert ds.impairment(np.array([-2.0]), np.array([-1.0])) == -0.5  # toward zero from below: a gain
    assert np.isnan(ds.impairment(np.zeros(3), np.ones(3)))
    assert np.isnan(ds.impairment(np.full(3, 0.5 * ds.INTACT_MIN), np.zeros(3)))  # too small to divide by
    assert ds.zscore(0.6, np.array([0.1, 0.1, 0.1])) == pytest.approx(5.0)  # SD 0 -> floor 0.1
    assert ds.zscore(1.0, np.array([0.0, 1.0, 2.0])) == 0.0


def synthetic():
    """Three trials; the loom set removes 90% of the loom response and none of the optomotor one, the
    LPTC set the reverse; random lesions remove 0, 10% or 20% of either."""
    t = np.array([0.9, 1.0, 1.1])
    resp = {"loom": {"intact": 10 * t, "loom": 1 * t, "lptc": 10 * t},
            "opt": {"intact": 4 * t, "loom": 4 * t, "lptc": 0.4 * t}}  # fmt: skip
    for f in resp:
        for k, keep in enumerate((1.0, 0.9, 0.8)):
            resp[f][f"r{k}"] = resp[f]["intact"] * keep
    return resp, ["r0", "r1", "r2"]


def test_double_dissociation_known_answer():
    resp, randoms = synthetic()
    s = ds.scores(resp, "loom", randoms)
    assert s["loom"]["I"]["loom"] == pytest.approx(0.9) and s["opt"]["I"]["loom"] == pytest.approx(0.0)
    # random I = 0, 0.1, 0.2: mean 0.1, SD 0.1 (the floor too)
    assert s["loom"]["z"] == pytest.approx(8.0) and s["opt"]["z"] == pytest.approx(-1.0)
    assert ds.si(resp, "loom", randoms, "loom") == pytest.approx(9.0)
    assert ds.si(resp, "lptc", randoms, "opt") == pytest.approx(9.0)
    assert rank_p(s["loom"]["I"]["loom"], [s["loom"]["I"][c] for c in randoms]) == 0.25


def test_bootstrap_is_paired_and_degenerate_for_scaled_trials():
    resp, randoms = synthetic()
    b = ds.bootstrap_si(resp, "loom", randoms, "loom", 200, np.random.default_rng(0))
    assert np.allclose(b, 9.0)  # every condition scales the same trials, so any resample gives 9
    lo, hi = ds.interval(b)
    assert lo == pytest.approx(9.0) and hi == pytest.approx(9.0)
    assert ds.interval(np.arange(1001.0)) == pytest.approx((25.0, 975.0))


def test_bootstrap_resamples_each_function_on_its_own_trials():
    resp, randoms = synthetic()
    resp["opt"] = {c: np.r_[x, x[:2]] for c, x in resp["opt"].items()}  # 5 trials against loom's 3
    b = ds.bootstrap_si(resp, "loom", randoms, "loom", 50, np.random.default_rng(1))
    assert np.isfinite(b).all()


@pytest.fixture(scope="module")
def e5():
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_e5_lesions.py"
    spec = importlib.util.spec_from_file_location("run_e5_lesions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_set_pairs_trials_across_stimuli_and_reads_lesioned_neurons_as_zero(e5):
    rng = np.random.default_rng(1)
    w = sp.csr_matrix(rng.normal(0, 20, (30, 30)) * (rng.random((30, 30)) < 0.2))
    cfg = e5.E5Config.model_construct(trials=2, dt=1.0, warmup_ms=5.0, gain_mv=0.275, drive_hz=80.0, seed=0)
    cur = rng.random((3, 5)).astype(np.float32) * 50
    groups = {"A": np.array([0, 1]), "B": np.array([5, 6, 7])}
    alive = np.ones(30, bool)
    out = e5.run_set(w, {"s1": cur, "s2": cur}, np.arange(5), alive, groups, 1.0, cfg)
    assert out["s1"]["A"].shape == (2, 3) and out["s1"]["B"].sum() > 0
    for g in groups:  # same currents, same initial state per trial, same Poisson events: same spikes
        assert np.array_equal(out["s1"][g], out["s2"][g])
    alive[[0, 1]] = False
    out = e5.run_set(lesion.silence(w, ~alive), {"s1": cur}, np.arange(5), alive, groups, 1.0, cfg)
    assert not out["s1"]["A"].any()
