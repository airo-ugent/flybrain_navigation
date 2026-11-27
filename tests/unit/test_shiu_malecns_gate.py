"""scripts/run_e1_shiu_malecns.py on toy inputs (no connectome data, CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from flybrain.config import PredictionCondition, ShiuPredictions
from scripts import run_e1_shiu_malecns as g

CFG = {
    "run_id": "t", "paper": "A", "experiment": "E1", "seed": 0, "engine": "torch_csr", "dt": 0.1,
    "step": "deterministic", "map_key": "0" * 16, "t_run_ms": 50.0, "n_trials": 2, "batch": 2,
    "max_spikes_per_trial": 8, "max_edges_per_trial": 64, "fraction_min": 0.8,
}  # fmt: skip


def _cfg(**kw) -> g.ShiuMaleCNSGateConfig:
    return g.ShiuMaleCNSGateConfig.model_validate(CFG | kw)


def _pred(pid, cond, readout, base, expect, base_readout=None):
    return {"id": pid, "location": "x", "claim": "x", "condition": cond, "readout": readout, "baseline": base,
            "baseline_readout": base_readout, "expect": expect, "experiment": "x",
            "shiu_v630": {"call": expect, "correct": True}}  # fmt: skip


def _doc() -> ShiuPredictions:
    return ShiuPredictions.model_validate(
        {
            "scoring": {"test": "sign", "alpha": 0.05},
            "id_map_v630_to_v783": {},
            "id_map_rejected": {},
            "neuron_sets": {k: {"source": "t", "ids": [1]} for k in ("stim", "out", "quiet", "gone")},
            "conditions": [
                {"name": "rest", "stimulate": {}},
                {"name": "drive", "stimulate": {"stim": 100.0}},
                {"name": "drive_gone", "stimulate": {"gone": 100.0}},
            ],
            "predictions": [
                _pred("P001", "drive", "out", "rest", "up"),
                _pred("P002", "drive", "quiet", "rest", "none"),
                _pred("P003", "drive_gone", "out", "rest", "up"),
                _pred("P004", "drive", "out", "rest", "up"),
            ],
        }
    )


def test_config_keeps_the_deterministic_step_in_its_hash():
    a, b = _cfg(), _cfg(step="compiled")
    assert "step" in a.model_dump() and a.config_hash() != b.config_hash()


def test_trial_kicks_depend_on_the_trial_seed_only():
    idx = np.array([3, 7])
    a = g.trial_kicks(idx, np.array([200.0, 200.0]), 10_000, 0.1, 5)
    b = g.trial_kicks(idx, np.array([200.0, 200.0]), 10_000, 0.1, 5)
    c = g.trial_kicks(idx, np.array([200.0, 200.0]), 10_000, 0.1, 6)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])
    assert set(a[1]) == {3, 7} and 300 < a[0].size < 500  # 2 neurons x 200 Hz x 1 s


def test_core_sets_drop_members_outside_the_core():
    members = pd.DataFrame({"set": ["s", "s", "s", "t"], "neuron_id": [5, 9, 5, 2]})
    sets, outside = g.core_sets(members, np.array([2, 5, 7]))
    assert sets["s"].index.tolist() == [1] and sets["s"].missing == [9] and outside == {"s": 1}
    assert sets["t"].index.tolist() == [0]


def test_runnable_needs_mapped_and_every_set_in_the_core():
    doc = _doc()
    empty = g.e1.ResolvedSet("gone", [], np.zeros(0, dtype=np.int64), [1])
    sets = {k: g.e1.ResolvedSet(k, [1], np.array([0]), []) for k in ("stim", "out", "quiet")} | {
        "gone": empty
    }
    keep = g.runnable(doc, {"P001", "P002", "P003"}, sets)
    assert [q.id for q in keep] == ["P001", "P002"]  # P003 drives an empty set, P004 is not mapped
    assert [c.name for c in g.condition_order(keep, doc.conditions)] == ["drive", "rest"]


def test_score_on_the_mapped_set_with_the_directional_subset_beside_it():
    doc = _doc()
    preds = [q for q in doc.predictions if q.id in ("P001", "P002")]
    rng = np.random.default_rng(0)
    per = {
        ("drive", "out"): 10 + rng.random(30),
        ("rest", "out"): np.zeros(30),
        ("drive", "quiet"): np.zeros(30),
    }
    rows, s = g.score(preds, per, 0.05, n_total=164, n_mapped=2, fraction_min=0.8, complete=False)
    assert s["predictions_scored"] == 1 and s["verdict"].startswith("partial")  # P002 lacks rest/quiet
    per[("rest", "quiet")] = np.zeros(30)
    rows, s = g.score(preds, per, 0.05, n_total=164, n_mapped=2, fraction_min=0.8, complete=True)
    assert [r["call"] for r in rows] == ["up", "none"] and s["reproduced"] == 2 and s["verdict"] == "pass"
    assert s["reproduced_by_expect"]["directional"] == {"n": 1, "reproduced": 1, "fraction": 1.0}
    assert s["fraction_over_all_164_unmapped_not_reproduced"] == pytest.approx(2 / 164)
    per[("drive", "out")] = np.zeros(30)  # a silent engine keeps the "none" row only
    _, s = g.score(preds, per, 0.05, n_total=164, n_mapped=2, fraction_min=0.8, complete=True)
    assert s["fraction_reproduced_mapped"] == 0.5 and s["verdict"] == "fail"
    assert s["reproduced_by_expect"]["directional"]["fraction"] == 0.0


def _chain() -> sp.csr_matrix:
    """0 -> 1 strong enough that one spike of 0 fires 1 (40 synapses x 0.275 mV)."""
    return sp.csr_matrix((np.array([40.0]), (np.array([0]), np.array([1]))), shape=(3, 3))


def test_run_batch_drives_refractory_free_targets_and_is_batch_invariant():
    cfg = _cfg(t_run_ms=100.0)
    w, idx, hz = _chain(), np.array([0]), np.array([400.0])
    both = g.run_batch(w, idx, hz, [11, 12], cfg, 1, device="cpu")["counts"]
    one = g.run_batch(w, idx, hz, [12], cfg, 1, device="cpu")["counts"]
    assert np.array_equal(both[1], one[0])
    assert both[:, 0].min() > 20 and both[:, 1].min() > 0 and both[:, 2].sum() == 0
    kicks = g.trial_kicks(idx, hz, 1000, 0.1, 11)[0]
    # refractory-free target: almost every kick fires it (Brian2 drops kicks in its own spike step only)
    assert both[0, 0] >= 0.9 * kicks.size


def test_run_condition_persists_trials_and_resumes(tmp_path, monkeypatch):
    cfg = _cfg(t_run_ms=20.0, batch=1)
    sets = {"stim": g.e1.ResolvedSet("stim", [1], np.array([0]), [])}
    cond = PredictionCondition(name="drive", stimulate={"stim": 400.0})
    counts, timings = g.run_condition(cond, _chain(), sets, cfg, tmp_path, 2, [1], device="cpu")
    assert counts.shape == (2, 3) and len(timings) == 2
    assert sorted(p.name for p in (tmp_path / "trials").iterdir()) == [
        "drive__trial000.npz",
        "drive__trial001.npz",
    ]
    monkeypatch.setattr(g, "run_batch", lambda *a, **k: pytest.fail("a trial on disk was rerun"))
    again, t2 = g.run_condition(cond, _chain(), sets, cfg, tmp_path, 2, [1], device="cpu")
    assert np.array_equal(counts, again) and t2 == []
