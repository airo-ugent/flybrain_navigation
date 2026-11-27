"""Added optic-lobe units (flybrain/frontend/ol_units): selection, scale rule, hash, freeze and stepping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flybrain.frontend.ol_units import FlyvisParams, OlUnits, build, freeze, load, pooled_rates, unit_hash

TYPES = ("T4a", "Tm30", "Mi1")  # Tm30: a flyvis type without outgoing flyvis edges


def _fv() -> FlyvisParams:
    edges = pd.DataFrame(
        {
            "source_type": ["T4a", "T4a", "T4a", "Mi1"],
            "target_type": ["T4b", "T5a", "Mi1", "T4a"],
            "sign": [1.0, 1.0, -1.0, 1.0],
            "strength": [0.1, 0.3, 0.2, 0.05],
        }
    )
    tau = pd.Series([0.01, 0.04, 0.1], index=list(TYPES))
    rest = pd.Series([0.2, 0.5, 0.6], index=list(TYPES))
    return FlyvisParams(tau, rest, edges)


def _anatomy() -> tuple[pd.DataFrame, pd.DataFrame]:
    neurons = pd.DataFrame(
        {
            "neuron_id": [1, 2, 3, 4, 10, 11, 12, 20],
            "type": ["T4a", "T4a", "Tm30", "Tm6", "LPi1", "Li2", "LPi1", "LC4"],
            "side": ["R", "R", "L", "R", "R", "L", "R", "R"],
            "sign": [1, 1, 1, 1, -1, 1, -1, 1],
        }
    )
    e = [  # pre, post, count, pre_class, part
        (1, 10, 4, "flyvis", "frontend"),
        (2, 10, 8, "flyvis", "frontend"),
        (3, 11, 5, "flyvis", "frontend"),
        (4, 10, 9, "missing_ol", "frontend"),  # Tm6: not a unit, not driven
        (11, 10, 2, "missing_ol", "frontend"),
        (20, 10, 3, "vpn", "core_ol"),  # VPN feedback onto a unit: left out
        (10, 20, 6, "missing_ol", "onto_vpn"),
        (11, 20, 1, "missing_ol", "onto_vpn"),
        (1, 20, 7, "flyvis", "onto_vpn"),
    ]
    iface = pd.DataFrame(e, columns=["pre", "post", "count", "pre_class", "part"])
    return neurons, iface


def test_units_and_rules():
    neurons, iface = _anatomy()
    t, rec = build(neurons, iface, _fv())
    # neuron 12 is LPi but makes no synapse onto a VPN; Tm6 is not a listed family
    assert t["units"]["neuron_id"].tolist() == [10, 11]
    assert rec["tau_s"] == pytest.approx(0.04) and rec["rest"] == pytest.approx(0.5)
    i = t["inputs"].set_index("pre")
    assert set(i.index) == {1, 2, 3, 11}  # Tm6 and the VPN are not inputs
    assert i.loc[1, "mean_count"] == i.loc[2, "mean_count"] == pytest.approx(6.0)  # (T4a, LPi1) class mean
    assert i.loc[1, "scale"] == pytest.approx(0.2)  # median over T4a's three edge types
    assert i.loc[3, "scale_rule"] == "sign" and i.loc[3, "scale"] == pytest.approx(0.1)  # Tm30, + edges
    assert i.loc[11, "source"] == "unit" and i.loc[11, "scale"] == pytest.approx(0.1)
    assert i.loc[3, "eye"] == "L" and i.loc[1, "eye"] == "R"
    o = t["outputs"]
    assert o[["pre", "post", "count", "sign"]].values.tolist() == [[10, 20, 6, -1], [11, 20, 1, 1]]


def test_multi_flyvis_type_splits_weight():
    neurons, iface = _anatomy()
    neurons.loc[neurons["neuron_id"] == 3, "type"] = "CT1"
    t, _ = build(neurons, iface, _fv())
    rows = t["inputs"][t["inputs"]["pre"] == 3]
    assert sorted(rows["flyvis_type"]) == ["CT1(Lo1)", "CT1(M10)"]
    assert rows["weight"].tolist() == [0.5, 0.5]


def test_hash_freeze_load(tmp_path):
    neurons, iface = _anatomy()
    t, rec = build(neurons, iface, _fv())
    h = unit_hash(t, rec)
    out = freeze(t, rec, {"test": True}, root=tmp_path)
    assert out.name == h[:16]
    t2, doc = load(out, expect=h)
    assert doc["sha256"] == h and unit_hash(t2, doc["record"]) == h
    assert freeze(t, rec, {"test": True}, root=tmp_path) == out  # existing id: checked, not rewritten
    t["inputs"].loc[0, "count"] += 1
    assert unit_hash(t, rec) != h


def test_operator_steps_and_currents():
    neurons, iface = _anatomy()
    t, rec = build(neurons, iface, _fv())
    u = OlUnits(t, rec, TYPES, np.array([20]), multiple=1.0)
    grey = np.full((2, len(TYPES), 7), 0.5)
    u.reset(grey)
    v0 = u.v.copy()
    np.testing.assert_allclose(u._update(v0, u.x), v0, atol=1e-6)  # steady state
    # a T4a step on the right eye moves only unit 10 one step later (sources at the previous step)
    act = grey.copy()
    act[0, 0] = 1.5
    seq = np.stack([act] * 3)
    v, cur = u.run(seq, grey)
    np.testing.assert_allclose(v[0], v0)
    w = 1.0 * 6.0 * 0.2  # sign * mean count * scale, for each of the two T4a neurons
    assert v[1, 0] - v0[0] == pytest.approx(2 * w * 1.0 * u.rate)
    assert v[1, 1] == pytest.approx(v0[1])
    assert cur[1, 0] == pytest.approx(-6 * max(v[1, 0], 0) + 1 * max(v[1, 1], 0))
    # the gate (b) multiple scales every edge into a unit
    u2 = OlUnits(t, rec, TYPES, np.array([20]), multiple=0.5)
    assert abs(u2.B).sum() == pytest.approx(0.5 * abs(u.B).sum())


def test_pooled_rates_ignores_missing_columns():
    a = np.array([[[1.0, -1.0, np.nan], [2.0, 2.0, 2.0]]] * 2)
    np.testing.assert_allclose(pooled_rates(a), [0.5, 2.0, 0.5, 2.0])


def test_variants():
    neurons, iface = _anatomy()
    t, rec = build(neurons, iface, _fv())
    grey = np.full((2, len(TYPES), 7), 0.5)
    base = OlUnits(t, rec, TYPES, np.array([20]))
    assert base.rate == pytest.approx(0.5) and base.U.nnz == 1  # tau 40 ms: dt / tau
    # (a) sub-stepping: 10 steps of 2 ms at tau 40 ms, the flyvis input held over the frame
    sub = OlUnits(t, rec, TYPES, np.array([20]), substeps=10)
    assert sub.rate == pytest.approx(0.002 / 0.04)
    sub.reset(grey)
    v0, x0 = sub.v.copy(), sub.x.copy()
    v = v0
    for _ in range(10):
        v = v + sub.rate * (-v + sub.rest + sub.B @ x0 + sub.U @ np.maximum(v, 0.0))
    act = grey.copy()
    act[0, 0] = 1.5
    sub.step(act)
    np.testing.assert_allclose(sub.v, v)  # the frame's input is the previous step's, held
    # (b) a tau floor
    assert OlUnits(t, rec, TYPES, np.array([20]), tau_min_s=0.08).rate == pytest.approx(0.25)
    # (c) no unit-to-unit edges
    assert OlUnits(t, rec, TYPES, np.array([20]), unit_edges=False).U.nnz == 0
    # normalisation: the two T4a neurons onto unit 10 share one per-type term
    nrm = OlUnits(t, rec, TYPES, np.array([20]), normalise=True)
    assert nrm.B[0, 0] == pytest.approx(base.B[0, 0] / 2)
    assert nrm.B[1, :].toarray() == pytest.approx(base.B[1, :].toarray())  # one Tm30 neuron: unchanged
