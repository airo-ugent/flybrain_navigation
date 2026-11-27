"""The block-relative change check (PI decision 2 of 2026-10-12; docs/decisions/wp3-ladder-block-check.md).

A swap rung moves an edge only within its block, and every swap keeps each neuron's edge count inside the
block, so its block structure caps the share of edges that can differ from the connectome. The cap comes
from the blocks alone (no instance is regenerated): per block, with P its presynaptic and Q its
postsynaptic neurons and A_x the pairs neuron x could hold (the other side's neurons less fixed edges and
new self-loops), a neuron with d_x = A_x edges keeps all of them (it is full); full neurons are peeled off
and the rest re-checked until none is; then each remaining neuron keeps at least 2 d_x - A_x of its edges,
the larger of the row and the column sums per block. Edges kept this way are kept by every instance, so
1 - kept / edges is an upper bound on the changeable share and a check against it is never flattered.

Beside the cap stands the chance level (:func:`chance_kept`, PI decision 14 of 2026-10-12): the share of
edges a random graph with the same block degrees keeps by chance, the level a well-mixed instance sits at.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .floor import FLOOR
from .rewire import rung_blocks, swappable
from .source import Source


def min_kept(pre, post, block, forbid_pre, forbid_post, forbid_block) -> tuple[int, int]:
    """(edges every within-block rewiring keeps, of which full neurons pin) for the edges (pre, post,
    block); the forbid arrays are pairs no rewiring may hold (fixed edges), in the same blocks."""
    pre, post, block = (np.asarray(x, dtype=np.int64) for x in (pre, post, block))
    m = len(pre)
    if not m:
        return 0, 0
    n_pre, n_post = pre.max() + 1, post.max() + 1
    rk, r = np.unique(block * n_pre + pre, return_inverse=True)
    ck, c = np.unique(block * n_post + post, return_inverse=True)
    rb, cb = rk // n_pre, ck // n_post
    nb = int(block.max()) + 1

    def ids(keys, b, x, size):
        """Row (or column) id of (b, x), -1 where the block has no such row."""
        ok = x < size
        k = np.where(ok, np.asarray(b, np.int64) * size + np.minimum(x, size - 1), -1)
        pos = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
        return np.where(ok & (keys[pos] == k), pos, -1)

    # forbidden pairs: fixed edges, and (x, x) wherever x is a row and a column of a block without that loop
    fr = ids(rk, forbid_block, np.asarray(forbid_pre, np.int64), n_pre)
    fc = ids(ck, forbid_block, np.asarray(forbid_post, np.int64), n_post)
    sr = np.arange(len(rk))
    sc = ids(ck, rb, rk % n_pre, n_post)
    loops = np.unique(r[pre == post])
    self_ok = (sc >= 0) & ~np.isin(sr, loops)
    fr, fc = np.concatenate([fr, sr[self_ok]]), np.concatenate([fc, sc[self_ok]])
    keep = (fr >= 0) & (fc >= 0)
    pair = np.unique(fr[keep] * len(ck) + fc[keep])
    fr, fc = pair // len(ck), pair % len(ck)

    frozen = np.zeros(m, bool)
    while True:
        live = ~frozen
        dr, dc = np.bincount(r[live], minlength=len(rk)), np.bincount(c[live], minlength=len(ck))
        on_r, on_c = dr > 0, dc > 0
        hit = on_r[fr] & on_c[fc]  # a pinned edge has a full end, which has no live edges left
        a_r = np.bincount(cb[on_c], minlength=nb)[rb] - np.bincount(fr[hit], minlength=len(rk))
        a_c = np.bincount(rb[on_r], minlength=nb)[cb] - np.bincount(fc[hit], minlength=len(ck))
        full = (on_r & (dr >= a_r))[r] | (on_c & (dc >= a_c))[c]
        if not (full & live).any():
            break
        frozen |= full
    rows = np.bincount(rb, weights=np.where(on_r, np.maximum(2 * dr - a_r, 0), 0), minlength=nb)
    cols = np.bincount(cb, weights=np.where(on_c, np.maximum(2 * dc - a_c, 0), 0), minlength=nb)
    pinned = int(frozen.sum())
    return pinned + int(np.maximum(rows, cols).sum()), pinned


def chance_kept(pre, post, block) -> float:
    """Expected number of the edges (pre, post, block) that a random rewiring with the same block degrees
    keeps: the sum over edges of min(1, d_pre d_post / m_b), with d_pre and d_post the edge's neurons'
    degrees inside its block and m_b the block's edges.

    A configuration-model approximation: it treats each pair as present with probability d_pre d_post /
    m_b, ignores the simple-graph constraints (no multi-edges, no new self-loops, no fixed pairs) and so
    undercounts edges that full neurons pin. On the worked examples of the record it is exact for two
    disjoint edges (1 of 2) and for the complement of a perfect matching on 3 x 3 (4 of 6, the uniform
    average over the 6 realisations), and low for a -> b, a -> d, c -> b (2.33 against 3, all pinned). So
    1 - chance can exceed the cap on small pinned blocks; in large sparse blocks the formula is the usual
    configuration-model overlap.
    """
    pre, post, block = (np.asarray(x, dtype=np.int64) for x in (pre, post, block))
    if not len(pre):
        return 0.0
    _, r = np.unique(block * (pre.max() + 1) + pre, return_inverse=True)
    _, c = np.unique(block * (post.max() + 1) + post, return_inverse=True)
    _, b = np.unique(block, return_inverse=True)
    p = np.bincount(r)[r] * np.bincount(c)[c] / np.bincount(b)[b]
    return float(np.minimum(p, 1.0).sum())


def max_changed_share(src: Source, rung: str) -> dict:
    """The block cap of ``rung`` on ``src``: the most edges any instance can change, as a share of the
    rewirable edges, with the share pinned by full neurons, the share the generator counts swappable
    (blocks with at least two distinct pre- and postsynaptic neurons) and the chance level beside the cap
    (:func:`chance_kept` over the rewirable edges: the share a random block-preserving graph keeps)."""
    e = src.rewirable
    pre, post = np.concatenate([src.pre[e], src.pre[~e]]), np.concatenate([src.post[e], src.post[~e]])
    b = rung_blocks(src, rung, pre, post)
    m = int(e.sum())
    kept, pinned = min_kept(pre[:m], post[:m], b[:m], pre[m:], post[m:], b[m:])
    chance = chance_kept(pre[:m], post[:m], b[:m]) / m
    return {
        "max_changed_share": 1.0 - kept / m,
        "pinned_share": pinned / m,
        "swappable_share": float(swappable(pre[:m], post[:m], b[:m], src.n).mean()),
        "chance_kept_share": chance,
        "chance_changed_share": 1.0 - chance,
        "kept_edges_min": kept,
        "rewirable_edges": m,
    }


def relative_table(floor: pd.DataFrame, caps: dict) -> pd.DataFrame:
    """Floor-table rows with the block cap and the relative share beside the absolute one; ``caps`` maps a
    rung to its :func:`max_changed_share`. The N3c check becomes relative (changed over the cap >= 0.90);
    N1's stays absolute (>= 0.95) and N5 has none."""
    from .validate import N1_MIN_CHANGED, N3_MIN_CHANGED

    t = floor[["rung", "seed", "instance", "edges_changed"]].copy()
    t["max_changed_share"] = t["rung"].map({r: c["max_changed_share"] for r, c in caps.items()})
    t["relative"] = t["edges_changed"] / t["max_changed_share"]
    t["check"] = t["rung"].map({"N3c": "relative >= 0.90", "N1": "absolute >= 0.95"}).fillna("none")
    passed = {"N3c": t["relative"] >= N3_MIN_CHANGED, "N1": t["edges_changed"] >= N1_MIN_CHANGED}
    t["passed"] = None
    for rung, ok in passed.items():
        t.loc[t["rung"] == rung, "passed"] = ok[t["rung"] == rung]
    return t.reset_index(drop=True)


def decided_table(floor: pd.DataFrame, caps: dict) -> pd.DataFrame:
    """The ladder report under PI decision 14 of 2026-10-12: :func:`relative_table` with the floor (the
    changed share of effective VPN-to-DN weight against 0.30, the validity of every rung), the chance level
    beside the cap (kept and changed shares of a random block-preserving graph, :func:`chance_kept`) and
    each check's role: a gate for N1, "reported, not a gate" for the type-level rungs (N3c, N3s, N3t)."""
    from .validate import check_role  # here: validate imports this module

    t = relative_table(floor, caps)
    t.insert(4, "kept_share", 1.0 - t["edges_changed"])
    for col in ("chance_kept_share", "chance_changed_share"):
        t[col] = t["rung"].map({r: c[col] for r, c in caps.items()}).astype(float)
    t["check_role"] = t["rung"].map(check_role)
    t["changed_share"] = floor["changed_share"].to_numpy()
    t["floor_passed"] = (t["changed_share"] >= FLOOR).where(t["rung"] != "identity")
    return t
