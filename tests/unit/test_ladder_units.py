"""Unit tests for the ladder: tie rules, swaps, blocks, distances, N5, N9 in both forms, N2, rescaling,
effective weight, changed shares, the N3c class rule, the N8 lesion sampler and the N6 projection."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from flybrain.ladder import floor, lesion, n6, rewire, source, validate
from flybrain.ladder.source import rewirable_mask
from tests.invariance.test_ladder import synthetic_source


def test_tie_rules_differ_only_on_ties():
    core = np.array([True, True, True, False])
    vpn = np.array([False, False, True, False])
    pre, post = np.array([0, 0, 1, 1, 3]), np.array([1, 2, 0, 1, 0])
    count, count_ol = np.array([4, 4, 4, 6, 2]), np.array([2, 0, 1, 1, 0])
    fixed = rewirable_mask(core, vpn, pre, post, count, count_ol, "ties_fixed")
    rewired = rewirable_mask(core, vpn, pre, post, count, count_ol, "ties_rewired")
    assert fixed.tolist() == [False, False, True, True, False]  # a tie, onto a VPN, two rewirable, front end
    assert rewired.tolist() == [True, False, True, True, False]
    with pytest.raises(ValueError):
        rewirable_mask(core, vpn, pre, post, count, count_ol, ">=")


def test_swap_keeps_degrees_and_makes_no_loops_or_multi_edges():
    rng = np.random.default_rng(0)
    n = 40
    a = rng.random((n, n)) < 0.2
    np.fill_diagonal(a, False)
    pre, post = np.nonzero(a)
    block = (pre % 2).astype(np.int64)
    fixed = np.array([3 * n + 5, 7 * n + 1], dtype=np.int64)
    fixed = fixed[~np.isin(fixed, pre.astype(np.int64) * n + post)]
    new, info = rewire.swap(pre, post, block, np.sort(fixed), n, rng)
    keys = pre.astype(np.int64) * n + new
    assert len(np.unique(keys)) == len(keys) and not np.isin(keys, fixed).any()
    assert not (pre == new).any()
    assert np.array_equal(np.bincount(new, minlength=n), np.bincount(post, minlength=n))
    for b in (0, 1):
        assert np.array_equal(
            np.bincount(new[block == b], minlength=n), np.bincount(post[block == b], minlength=n)
        )
    assert info["accepted_swaps"] >= rewire.SWAPS_PER_EDGE * info["swappable_edges"] > 0 and info["settled"]
    assert info["retained_by_pass"][-1] < 0.5


def test_n5_keeps_counts_per_sign_and_every_receiver():
    src = synthetic_source()
    inst = rewire.generate(src, "N5", seed=0)
    sign = src.neurons["sign"].to_numpy()
    e = src.rewirable
    for s in (1, -1):
        assert sorted(inst.count[sign[inst.pre] == s]) == sorted(src.count[e][sign[src.pre[e]] == s])
        assert set(inst.post[sign[inst.pre] == s]) == set(src.post[e][sign[src.pre[e]] == s])


def test_identity_weights_are_exact():
    src = synthetic_source()
    inst = rewire.generate(src, "identity", seed=0)
    sign = src.neurons["sign"].to_numpy()
    assert np.array_equal(inst.weight, sign[inst.pre] * inst.count)


def test_effective_weight_matches_dense_paths():
    src = synthetic_source()
    inst = rewire.generate(src, "N1", seed=1)
    nb = src.neurons
    fixed = ~src.rewirable
    pre = np.concatenate([src.pre[fixed], inst.pre])
    post = np.concatenate([src.post[fixed], inst.post])
    w = np.concatenate([src.count[fixed].astype(float), np.abs(inst.weight)])
    m = np.zeros((src.n, src.n))
    np.add.at(m, (pre, post), w)
    m = m / m.sum(axis=0, keepdims=True).clip(min=1e-300)
    core = nb["core"].to_numpy()
    m[~core, :] = 0
    m[:, ~core] = 0
    total = m + m @ m + m @ m @ m
    want = total[np.ix_(nb["vpn"].to_numpy(), nb["dn"].to_numpy())]
    np.testing.assert_allclose(floor.effective_weight(src, inst), want, rtol=1e-12, atol=1e-15)


def test_edge_and_synapse_shares_and_changed_share():
    ref = (np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([2, 3, 5]))
    assert validate.edge_and_synapse_shares(ref, ref, 3) == (0.0, 0.0)
    moved = (np.array([0, 0, 1]), np.array([1, 2, 0]), np.array([2, 3, 5]))
    assert validate.edge_and_synapse_shares(ref, moved, 3) == pytest.approx((1 / 3, 0.5))
    e = np.array([[1.0, 3.0]])
    assert floor.changed_share(e, e) == 0.0
    assert floor.changed_share(e, np.array([[2.0, 2.0]])) == pytest.approx(0.5)


def test_a_two_edge_block_ends_in_either_state():
    """The chain is lazy, so a block of two edges does not just follow the pass parity."""
    pre, post = np.array([0, 2]), np.array([1, 3])
    ends = set()
    for seed in range(12):
        new, _ = rewire.swap(
            pre, post, np.zeros(2, np.int64), np.array([], np.int64), 4, np.random.default_rng(seed)
        )
        ends.add(tuple(new))
    assert ends == {(1, 3), (3, 1)}


def test_swappable_needs_two_distinct_ends_per_block():
    # block 0: one presynaptic neuron (a star, no swap possible); block 1: 2 x 2; block 2: one edge
    pre, post = np.array([0, 0, 1, 2, 3]), np.array([5, 6, 7, 8, 9])
    block = np.array([0, 0, 1, 1, 2])
    assert rewire.swappable(pre, post, block, 10).tolist() == [False, False, True, True, False]


def test_n3t_blocks_ignore_the_postsynaptic_sign():
    nb = pd.DataFrame(
        {"neuron_id": [1, 2, 3, 4], "type": ["A", "A", "X", "X"], "side": "R", "sign": [1, -1, 1, -1]}
    )
    lab = rewire.type_label(nb)
    b = rewire.pair_blocks(lab, lab, nb["sign"].to_numpy(), np.array([0, 0, 1, 1]), np.array([2, 3, 2, 3]))
    assert b[0] == b[1] and b[2] == b[3] and b[0] != b[2]  # post sign ignored, pre sign kept


def test_n3s_falls_back_to_n3t_and_splits_vpn_outputs_by_bin():
    src = synthetic_source()
    e = src.rewirable
    pre, post = src.pre[e], src.post[e]
    n3t = rewire.rung_blocks(src, "N3t", pre, post)
    assert np.array_equal(rewire.rung_blocks(src, "N3s", pre, post), n3t)
    info = rewire.generate(src, "N3s", 0).info
    assert info["receptive_field_bins"] is False and "placeholder" in info["placeholder"]
    nb = src.neurons.assign(rf_bin=np.where(src.neurons["vpn"], np.arange(src.n) % 2, -1))
    binned = rewire.rung_blocks(dataclasses.replace(src, neurons=nb), "N3s", pre, post)
    vo = nb["vpn"].to_numpy()[pre]
    assert len(np.unique(binned[vo])) > len(np.unique(n3t[vo]))
    assert len(np.unique(binned[~vo])) == len(np.unique(n3t[~vo]))


def test_distances_and_n1_shortcuts():
    # 0 -> 1 -> 2 -> 3; distances from {0}
    d = rewire.distances(
        5, np.array([0, 1, 2]), np.array([1, 2, 3]), np.ones(5, bool), np.eye(5, dtype=bool)[0]
    )
    assert d.tolist() == [0, 1, 2, 3, -1]
    src = synthetic_source()
    n1 = rewire.generate(src, "N1", 0)
    ref, now = (
        rewire.path_distances(src, src.pre[src.rewirable], src.post[src.rewirable]),
        rewire.path_distances(src, n1.pre, n1.post),
    )
    n4 = rewire.generate(src, "N4", 0)
    assert all(
        np.array_equal(a, b) for a, b in zip(ref, rewire.path_distances(src, n4.pre, n4.post), strict=True)
    )
    assert not all(np.array_equal(a, b) for a, b in zip(ref, now, strict=True))  # N1 moves some distance


def test_n9_keeps_block_counts_and_means():
    src = synthetic_source()
    e = src.rewirable
    inst = rewire.generate(src, "N9", 3)
    _, _, bp, bq, edges, total, _ = rewire.n9_blocks(src, src.pre[e], src.post[e], src.count[e])
    _, _, ip, iq, iedges, itotal, inv = rewire.n9_blocks(src, inst.pre, inst.post, inst.count)
    assert np.array_equal(bp, ip) and np.array_equal(bq, iq) and np.array_equal(edges, iedges)
    np.testing.assert_allclose(itotal, total)
    assert np.allclose(inst.count, (total / edges)[inv])


def test_compressed_n9_effective_weight_matches_the_dense_expansion():
    src = synthetic_source()
    inst = rewire.generate(src, "N9c", 0)
    nb = src.neurons
    gp, gq = inst.groups[:, 0], inst.groups[:, 1]
    mean = np.zeros((gp.max() + 1, gq.max() + 1))
    mean[inst.pre, inst.post] = inst.count
    m = np.zeros((src.n, src.n))
    fixed = ~src.rewirable
    np.add.at(m, (src.pre[fixed], src.post[fixed]), src.count[fixed].astype(float))
    ok_p, ok_q = gp >= 0, gq >= 0
    m[np.ix_(ok_p, ok_q)] += mean[np.ix_(gp[ok_p], gq[ok_q])]
    m = m / m.sum(axis=0, keepdims=True).clip(min=1e-300)
    core = nb["core"].to_numpy()
    m[~core, :] = 0
    m[:, ~core] = 0
    total = m + m @ m + m @ m @ m
    want = total[np.ix_(nb["vpn"].to_numpy(), nb["dn"].to_numpy())]
    np.testing.assert_allclose(floor.effective_weight(src, inst), want, rtol=1e-10, atol=1e-15)
    # N9c is the expectation of N9: the block totals agree
    n9 = rewire.generate(src, "N9", 0)
    sizes = np.bincount(gp[ok_p])[inst.pre] * np.bincount(gq[ok_q])[inst.post]
    np.testing.assert_allclose((inst.count * sizes).sum(), n9.count.sum())


def test_n2_permutes_counts_on_the_same_edges():
    src = synthetic_source()
    inst = rewire.generate(src, "N2", 0)
    e = src.rewirable
    assert np.array_equal(np.lexsort((inst.post, inst.pre)), np.arange(len(inst.pre)))
    assert sorted(inst.count) == sorted(src.count[e]) and not np.array_equal(inst.count, src.count[e])


def test_coarse_class_and_primary_neuropil():
    hl = pd.Series(["LB3", None, "putative_primary", "TBD"])
    neuropil = pd.Series(["SMP", "GNG", None, "AL"])
    sc = pd.Series(["cb_intrinsic", "descending_neuron", "cb_intrinsic", None])
    got = source.coarse_class(hl, neuropil, sc).tolist()
    assert got == ["hl:LB3", "np:GNG|descending_neuron", "np:none|cb_intrinsic", "np:AL|none"]
    roi = pd.DataFrame(
        {
            "neuron_id": [1, 1, 1, 2, 2],
            "roi": ["SMP(L)", "SMP(R)", "<unspecified>", "LegNp(T1)(L)", "CentralBrain-unspecified"],
            "pre": [3, 3, 50, 1, 9],
            "post": [0, 1, 0, 0, 9],
        }
    )
    assert source.primary_neuropil(roi).to_dict() == {1: "SMP", 2: "LegNp(T1)"}


def test_lesion_sampler_matches_the_set():
    table = pd.DataFrame(
        {
            "type": ["T1", "T2", "A", "B", "C", "D", "E"],
            "neurons": [30, 15, 15, 14, 16, 30, 15],
            "out_strength": [150.0, 75.0, 70.0, 75.0, 80.0, 300.0, 75.0],
            "dn_distance_class": [1, 2, 1, 1, 1, 1, 2],
        }
    )
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(30):
        picks, _ = lesion.sample(table, ["T1", "T2"], rng)
        t = table.set_index("type").loc[picks]
        assert abs(t["neurons"][t["dn_distance_class"] == 1].sum() - 30) <= 3 and "E" in picks
        assert abs(t["out_strength"].sum() - 225) <= 22.5  # D fits the count, never the out-strength
        seen |= set(picks)
    assert seen == {"A", "B", "C", "E"}
    with pytest.raises(ValueError):
        lesion.sample(table, ["T1", "T2"], rng, exclude=["E"])
    src = synthetic_source()
    t = lesion.vpn_types(src, rewire.generate(src, "identity", 0))
    assert t["neurons"].sum() == (src.neurons["vpn"] & src.neurons["type"].notna()).sum()
    with pytest.raises(ValueError, match="groups"):
        lesion.vpn_types(src, rewire.generate(src, "N9c", 0))


def test_n6_projection_is_seeded():
    a, b = n6.projection(40, 7, seed=1), n6.projection(40, 7, seed=1)
    assert a.shape == (40, 7) and np.array_equal(a, b) and not np.array_equal(a, n6.projection(40, 7, 2))
