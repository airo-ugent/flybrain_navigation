"""Ladder invariants (docs/06 section 5) for every rung on a synthetic source.

Every rung passes its validator under both tie rules; a broken invariant (an interface edge moved, a
degree changed, an in-strength off, a block left, a distance shortened) raises. A last test reads the
pilot instances written under data/derived/ladder/ when they exist.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from flybrain.ladder import instance, rewire, validate
from flybrain.ladder.source import TIE_RULES, Source, rewirable_mask


def synthetic_source(tie_rule: str = "ties_rewired", seed: int = 3, n: int = 90) -> Source:
    """Optic-lobe neurons, VPNs, DNs and central neurons with types, sides and both signs; random edges."""
    rng = np.random.default_rng(seed)
    kind = np.array(["ol"] * 12 + ["vpn"] * 14 + ["dn"] * 8 + ["central"] * (n - 34))
    types = np.array([f"{k}{i % 5}" for i, k in enumerate(kind)], dtype=object)
    types[rng.random(n) < 0.08] = None
    side = rng.choice(np.array(["L", "R", None], dtype=object), n, p=[0.45, 0.45, 0.1])
    neurons = pd.DataFrame(
        {
            "neuron_id": np.arange(1000, 1000 + n, dtype=np.int64),
            "sign": np.where(rng.random(n) < 0.3, -1, 1).astype(np.int8),
            "type": types,
            "side": side,
            "core": kind != "ol",
            "vpn": kind == "vpn",
            "dn": kind == "dn",
            "superclass": kind,
            "coarse_class": np.array([f"hl:{i % 4}" if i % 3 else f"np:X|{k}" for i, k in enumerate(kind)]),
        }
    )
    a = rng.random((n, n)) < 0.18
    np.fill_diagonal(a, False)
    pre, post = np.nonzero(a)
    count = rng.geometric(0.25, len(pre)).astype(np.int32)
    ol = ~neurons["core"].to_numpy()
    count_ol = np.where(ol[pre] | ol[post], count, 0)
    tie = rng.random(len(pre)) < 0.03
    count = np.where(tie, 2 * np.maximum(count // 2, 1), count).astype(np.int32)
    count_ol = np.where(tie, count // 2, count_ol)
    core, vpn = neurons["core"].to_numpy(), neurons["vpn"].to_numpy()
    rew = rewirable_mask(core, vpn, pre, post, count, count_ol, tie_rule)
    return Source(
        neurons,
        pre.astype(np.int32),
        post.astype(np.int32),
        count,
        rew,
        {"synthetic": str(seed), "tie_rule": tie_rule},
    )


@pytest.mark.parametrize("tie_rule", TIE_RULES)
@pytest.mark.parametrize("rung", rewire.RUNGS)
def test_every_rung_passes_its_validator(rung, tie_rule):
    src = synthetic_source(tie_rule)
    rep = validate.validate(src, rewire.generate(src, rung, seed=1))
    assert all(rep["checks"].values())
    if rung in ("identity", "N2"):
        assert rep["edges_changed"] == 0.0 and (rep["synapses_changed"] == 0.0) == (rung == "identity")
    elif rung != "N9c":  # small blocks leave N3, N4s and N9 little room on this graph
        assert rep["edges_changed"] > (0.05 if rung in ("N3c", "N3t", "N3s", "N4s", "N9") else 0.3)


def test_fixed_edges_never_move_and_in_strength_holds_per_sign():
    src = synthetic_source()
    inst = rewire.generate(src, "N1", seed=2)
    sign = src.neurons["sign"].to_numpy()
    fixed = ~src.rewirable
    pre = np.concatenate([src.pre[fixed], inst.pre])
    post = np.concatenate([src.post[fixed], inst.post])
    w = np.concatenate([sign[src.pre[fixed]] * src.count[fixed], inst.weight])
    full = rewire.in_strength(src.n, sign, pre, post, w)
    ref = rewire.in_strength(src.n, sign, src.pre, src.post, src.count)
    np.testing.assert_allclose(full, ref, rtol=1e-12)


def test_validator_refuses_broken_instances():
    src = synthetic_source()
    n1 = rewire.generate(src, "N1", seed=0)
    onto_vpn = np.flatnonzero(src.neurons["vpn"].to_numpy())[0]
    post = n1.post.copy()
    post[0] = onto_vpn
    with pytest.raises(validate.LadderInvariantError):
        validate.validate(src, dataclasses.replace(n1, post=post))
    with pytest.raises(validate.LadderInvariantError):
        validate.validate(src, dataclasses.replace(n1, weight=n1.weight * 1.01))
    n5 = rewire.generate(src, "N5", seed=0)
    with pytest.raises(validate.LadderInvariantError, match="out-degree"):
        validate.validate(src, dataclasses.replace(n5, rung="N1"))
    with pytest.raises(validate.LadderInvariantError, match="block"):
        validate.validate(src, dataclasses.replace(n1, rung="N3s"))
    with pytest.raises(validate.LadderInvariantError, match=r"block|distance"):
        validate.validate(src, dataclasses.replace(n1, rung="N4"))
    n9 = rewire.generate(src, "N9", seed=0)
    with pytest.raises(validate.LadderInvariantError, match="block"):
        validate.validate(src, dataclasses.replace(n9, count=n9.count * 1.01, weight=n9.weight * 1.01))
    n9c = rewire.generate(src, "N9c", seed=0)
    with pytest.raises(validate.LadderInvariantError, match="totals"):
        validate.validate(src, dataclasses.replace(n9c, count=n9c.count * 1.01))


def test_instances_regenerate_bit_identically(tmp_path):
    src = synthetic_source()
    for rung in rewire.RUNGS:
        a, b = rewire.generate(src, rung, 4), rewire.generate(src, rung, 4)
        out = instance.write(src, a, validate.validate(src, a), root=tmp_path)
        assert instance.write(src, b, {}, root=tmp_path) == out
        doc, table = instance.read(out)
        assert doc["rung"] == rung and len(table) == (len(a.pre) if rung == "N9c" else src.rewirable.sum())
    other = rewire.generate(src, "N1", 5)
    with pytest.raises(ValueError, match="differ"):
        instance.write(src, dataclasses.replace(other, seed=4), {}, root=tmp_path)


def test_written_pilot_instances_verify():
    dirs = sorted(instance.ROOT.glob("*/[0-9a-f]*")) if instance.ROOT.is_dir() else []
    if not dirs:
        pytest.skip("no pilot instances under data/derived/ladder/")
    for d in dirs[:3]:
        doc, _ = instance.read(d)
        assert doc["id"] == d.name


@pytest.mark.parametrize("tie_rule", TIE_RULES)
def test_identity_rewire_equals_the_direct_path(tie_rule, tmp_path, monkeypatch):
    """docs/06 section 5: the identity instance gives the core weights of the connectome bit for bit."""
    from flybrain.connectome.graph import ConnectomeGraph
    from flybrain.connectome.signs import SIGN_SOURCES
    from flybrain.core import operating_point as op

    src = synthetic_source(tie_rule)
    nb = src.neurons
    sign = nb["sign"].to_numpy()
    neurons = pd.DataFrame(
        {
            "neuron_id": nb["neuron_id"],
            "type": nb["type"],
            "superclass": np.where(nb["core"], "central", "ol_intrinsic").astype(object),
            "side": nb["side"],
            "nt": np.where(sign < 0, "gaba", "acetylcholine").astype(object),
            "sign": nb["sign"].astype(np.int8),
            "sign_source": SIGN_SOURCES[0],
        }
    )
    edges = pd.DataFrame(
        {
            "pre": src.pre,
            "post": src.post,
            "count": src.count,
            "weight": (sign[src.pre] * src.count).astype(np.int32),
        }
    )
    graph = ConnectomeGraph("synthetic", "0", neurons, edges).validate()
    core = op.core_neurons(graph)
    assert np.array_equal(core["graph_index"], np.flatnonzero(nb["core"]))
    direct = op.connectome_weights(graph, core)

    monkeypatch.setattr(op, "_ladder_source", lambda tie: src)
    path = instance.write(src, rewire.generate(src, "identity", 0), {}, root=tmp_path)
    w, doc = op.instance_weights(path, core)
    assert doc["rung"] == "identity"
    assert w.nnz == direct.nnz and (w != direct).nnz == 0
    path = instance.write(src, rewire.generate(src, "N9c", 0), {}, root=tmp_path)
    with pytest.raises(ValueError, match="compressed N9"):
        op.instance_weights(path, core)


def test_n9_keeps_in_strength_where_defined_and_reports_the_rest():
    src = synthetic_source()
    rep = validate.validate(src, rewire.generate(src, "N9", seed=0))
    assert rep["checks"]["in-strength per sign kept"]
    assert set(rep["in_strength_undefined"]) >= {"input_share_lost", "input_share_gained_at_factor_1"}
    rep = validate.validate(src, rewire.generate(src, "N9c", seed=0))
    assert "in-strength per sign kept" in rep["skipped"]
