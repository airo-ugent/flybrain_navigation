"""Unit tests for the block-relative change check: the worked examples of
docs/decisions/wp3-ladder-block-check.md, fixed pairs and self-loops, a lower bound against brute force,
and the source-level cap on the synthetic source."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from flybrain.ladder import blockcheck, rewire, validate
from tests.invariance.test_ladder import synthetic_source

NONE = (np.zeros(0, np.int64),) * 3


def kept(edges, block=None, forbid=()):
    pre, post = (np.array([e[i] for e in edges]) for i in (0, 1))
    block = np.zeros(len(edges), np.int64) if block is None else np.asarray(block)
    f = [np.array([x[i] for x in forbid], np.int64) for i in (0, 1)] if forbid else list(NONE[:2])
    return blockcheck.min_kept(pre, post, block, f[0], f[1], np.zeros(len(f[0]), np.int64))


def exact_min_kept(edges, forbid=()):
    """Smallest overlap with ``edges`` over every simple graph on the block's neurons with the same
    degrees, no new self-loop and no forbidden pair (brute force)."""
    P, Q = sorted({a for a, _ in edges}), sorted({b for _, b in edges})
    orig = set(edges)
    pairs = [(a, b) for a in P for b in Q if (a != b or (a, b) in orig) and (a, b) not in set(forbid)]

    def degrees(g):
        return [sum(a == x for a, _ in g) for x in P], [sum(b == x for _, b in g) for x in Q]

    best = len(edges)
    for pick in itertools.combinations(pairs, len(edges)):
        if degrees(pick) == degrees(edges):
            best = min(best, len(orig & set(pick)))
    return best


def test_worked_examples():
    a, b, c, d, e, f = range(6)
    assert kept([(a, b), (c, d)]) == (0, 0)  # one swap moves both edges
    assert kept([(a, b), (a, d), (c, b)]) == (3, 3)  # a and b full, then c: nothing moves
    assert kept([(a, b), (a, d), (c, d), (c, f), (e, b), (e, f)]) == (3, 0)  # density 2/3: half stays
    assert kept([(a, b)]) == (1, 1) and kept([(a, b), (a, d)]) == (2, 2)  # one pre- or postsynaptic neuron


def test_blocks_are_separate():
    edges = [(0, 1), (2, 3), (0, 3), (2, 1)]
    assert kept(edges, block=[0, 0, 1, 1]) == (0, 0)
    assert kept(edges, block=[0, 1, 2, 3]) == (4, 4)


def test_fixed_pairs_and_self_loops_are_forbidden():
    assert kept([(0, 1), (2, 3)], forbid=[(0, 3)]) == (2, 2)  # the swap's new edge is fixed
    assert kept([(0, 1), (1, 0)]) == (2, 2)  # the swap would make two self-loops
    assert kept([(0, 0), (1, 2)]) == (0, 0)  # a source self-loop may move away


def test_lower_bound_against_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(150):
        mat = rng.random((4, 4)) < rng.uniform(0.2, 0.8)
        # neurons 2 and 3 are on both sides, so self-loops arise
        edges = [(int(i), int(j) + 2) for i, j in zip(*np.nonzero(mat), strict=True)]
        if not edges:
            continue
        forbid = [(0, 5)] if (0, 5) not in edges and rng.random() < 0.5 else []
        k, pinned = kept(edges, forbid=forbid)
        assert pinned <= k <= exact_min_kept(edges, forbid), edges


def test_source_cap_bounds_every_swap_instance():
    src = synthetic_source()
    for rung in ("N1", "N3c"):
        cap = blockcheck.max_changed_share(src, rung)
        assert 0.0 <= cap["max_changed_share"] <= 1.0 and cap["pinned_share"] <= 1 - cap["max_changed_share"]
        rep = validate.validate(src, rewire.generate(src, rung, seed=0))
        assert rep["edges_changed"] <= cap["max_changed_share"] + 1e-12
    cc = rep["change_check"]  # N3c's check is relative to its cap
    assert cc["relative"] == cc["edges_changed"] / cc["max_changed_share"] and cc["relative_min"] == 0.9
    assert cc["passed"] == (cc["relative"] >= 0.9)
    assert blockcheck.max_changed_share(src, "N3c")["max_changed_share"] < 1.0


def test_relative_table_keeps_the_absolute_share_beside_the_relative():
    floor = pd.DataFrame(
        {
            "rung": ["identity", "N5", "N1", "N3c", "N3c"],
            "seed": [0, 0, 0, 0, 1],
            "instance": list("abcde"),
            "edges_changed": [0.0, 0.997, 0.96, 0.7, 0.6],
        }
    )
    caps = {"N3c": {"max_changed_share": 0.75}, "N1": {"max_changed_share": 1.0}}
    t = blockcheck.relative_table(floor, caps)
    assert t["edges_changed"].tolist() == floor["edges_changed"].tolist()
    n3c = t[t["rung"] == "N3c"]
    assert np.allclose(n3c["relative"], [0.7 / 0.75, 0.8]) and n3c["passed"].tolist() == [True, False]
    assert t.loc[t["rung"] == "N1", "passed"].tolist() == [True]  # absolute, unchanged
    assert t.loc[t["rung"] == "N5", "check"].tolist() == ["none"] and t.loc[1, "passed"] is None


def chance(edges, block=None):
    pre, post = (np.array([e[i] for e in edges]) for i in (0, 1))
    block = np.zeros(len(edges), np.int64) if block is None else np.asarray(block)
    return blockcheck.chance_kept(pre, post, block)


def exact_chance_kept(edges):
    """Mean overlap with ``edges`` over every simple graph on the block's neurons with the same degrees
    (no self-loops among new pairs; brute force, uniform over realisations)."""
    P, Q = sorted({a for a, _ in edges}), sorted({b for _, b in edges})
    orig = set(edges)
    pairs = [(a, b) for a in P for b in Q if a != b or (a, b) in orig]

    def degrees(g):
        return [sum(a == x for a, _ in g) for x in P], [sum(b == x for _, b in g) for x in Q]

    overlaps = [
        len(orig & set(pick))
        for pick in itertools.combinations(pairs, len(edges))
        if degrees(pick) == degrees(edges)
    ]
    return float(np.mean(overlaps))


def test_chance_level_on_the_toy_graphs():
    a, b, c, d, e, f = range(6)
    two = [(a, b), (c, d)]
    matching = [(a, b), (a, d), (c, d), (c, f), (e, b), (e, f)]
    pinned = [(a, b), (a, d), (c, b)]
    assert chance(two) == exact_chance_kept(two) == 1.0  # the identity or the swap, one edge kept on average
    assert np.isclose(chance(matching), 4.0) and np.isclose(exact_chance_kept(matching), 4.0)
    assert np.isclose(chance(pinned), 1 + 4 / 3) and exact_chance_kept(pinned) == 3.0  # the approximation
    assert chance([(a, b)]) == 1.0 and chance(two, block=[0, 1]) == 2.0  # single-edge blocks keep all
    assert chance([]) == 0.0


def test_chance_level_beside_the_cap_on_the_synthetic_source():
    src = synthetic_source()
    for rung in ("N1", "N3c"):
        cap = blockcheck.max_changed_share(src, rung)
        assert 0.0 < cap["chance_kept_share"] < 1.0
        assert np.isclose(cap["chance_kept_share"] + cap["chance_changed_share"], 1.0)
    rep = validate.validate(src, rewire.generate(src, "N3c", seed=0))
    cc = rep["change_check"]
    assert cc["role"] == "reported, not a gate" and cc["chance_changed_share"] == cap["chance_changed_share"]
    assert validate.validate(src, rewire.generate(src, "N1", seed=0))["change_check"]["role"] == "gate"
    assert [validate.check_role(r) for r in ("N1", "N4", "N4s", "N3c", "N3s", "N3t", "N5")] == [
        "gate",
        "gate",
        "gate",
        "reported, not a gate",
        "reported, not a gate",
        "reported, not a gate",
        None,
    ]


def test_decided_table_reports_floor_cap_and_chance_with_the_roles():
    floor = pd.DataFrame(
        {
            "rung": ["identity", "N5", "N1", "N3c", "N3c"],
            "seed": [0, 0, 0, 0, 1],
            "instance": list("abcde"),
            "edges_changed": [0.0, 0.997, 0.96, 0.7, 0.6],
            "changed_share": [0.0, 2.9, 1.9, 0.8, 0.2],
        }
    )
    caps = {
        "N3c": {"max_changed_share": 0.75, "chance_kept_share": 0.3, "chance_changed_share": 0.7},
        "N1": {"max_changed_share": 1.0, "chance_kept_share": 0.01, "chance_changed_share": 0.99},
    }
    t = blockcheck.decided_table(floor, caps)
    assert np.allclose(t["kept_share"], 1 - floor["edges_changed"])
    n3c = t[t["rung"] == "N3c"]
    assert n3c["check_role"].tolist() == ["reported, not a gate"] * 2
    assert n3c["floor_passed"].tolist() == [True, False] and n3c["chance_kept_share"].tolist() == [0.3, 0.3]
    assert t.loc[t["rung"] == "N1", "check_role"].tolist() == ["gate"]
    assert t.loc[t["rung"] == "N5", "check_role"].isna().all() and pd.isna(t.loc[0, "floor_passed"])
