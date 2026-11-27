"""Rung generators and the in-strength rescaling (docs/04 E2, docs/01 section 5.8).

Every instance, the connectome included, goes through :func:`generate`: the connectome is the rung
``identity`` (docs/06 principle 6). Only the source's rewirable edges move; each keeps its presynaptic
neuron and synapse count (counts travel with edges) except under N5, N9 and N9c, which draw new graphs, and
N2, which permutes the counts. Afterwards each neuron's rewirable input is rescaled to its original
in-strength per sign, so with the fixed edges untouched every neuron keeps its in-strength per sign
(docs/01 section 5.8). Only N9 can leave a neuron without sampled input of a sign it had (reported by the
validator) or give it input of a sign it had none of (kept at the block-mean count, factor 1 [design]).

- ``N1``: signed double-edge swaps (a->b, c->d) to (a->d, c->b) within the presynaptic sign
  [@maslov2002specificity]; keeps out-degree and in-degree per sign.
- ``N4``: N1 swaps within (sign; each end's distance from the VPNs and to the DN pool) classes, so every
  neuron keeps its predecessors' and successors' distances and with them its own: no shortcut appears.
  ``N4s``: N4 with both sides fixed (keeps each edge ipsi- or contralateral).
- ``N3c``: swaps within (pre class, pre side, sign, post class, post side) blocks, the class the
  annotation-based coarse class of the source (hemilineage, else primary neuropil plus superclass).
- ``N3t``: the same with cell types as classes. Untyped neurons are singleton types; a missing side is
  its own label.
- ``N3s``: N3t whose VPN output edges also stay within the VPN's receptive-field bin. The bins and the
  column windows are placeholders in the frozen input map, so N3s falls back to N3t and says so.
- ``N9``: per (type, side, sign, type, side) block the source's edge count drawn as uniform distinct pairs
  carrying the block-mean count, column offset pooled while the column windows are placeholders, then
  rescaled per neuron and sign like every other rung (ladder/0.4; ladder/0.3 kept the block means).
  ``N9c``: the compressed form, one unit per group with the block's mean count per neuron pair; its
  units are groups, so it keeps each group's in-strength per sign, not a neuron's.
- ``N2``: counts permuted over the source's edges within the presynaptic sign.
- ``N5``: per sign, as many edges as the source, presynaptic neurons drawn uniformly from those that send
  rewirable edges of that sign, every neuron that received such input gets at least one edge and the rest
  go to uniformly drawn receivers, the sign's counts permuted over the new edges.

Swaps run in passes: each edge is proposed once per pass and a valid proposal is taken with probability
1/2 (a lazy chain: a block of two edges would otherwise swap back and forth with the pass parity). An
edge is swappable when its block has at least two distinct presynaptic and two distinct postsynaptic
neurons. Passes continue until the accepted swaps reach ``SWAPS_PER_EDGE`` per swappable edge (docs/04
E2: at least ten swaps per eligible edge) and then until the share of source edges still present
changes by under 1% over the last 10% of passes; ``MAX_PASSES`` is a safety stop, and an instance that
stops there short of the swap target fails its validator.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csgraph

from flybrain.config import canonical_json, sha256_hex

from .source import Source

GENERATOR_VERSION = "ladder/0.3"
RUNG_VERSIONS = {"N9": "ladder/0.4"}  # N9 rescaled per neuron since 0.4; other rungs unchanged since 0.3
RUNGS = ("identity", "N5", "N1", "N4", "N4s", "N3c", "N3t", "N3s", "N9", "N9c", "N2")
SWAP_RUNGS = ("N1", "N4", "N4s", "N3c", "N3t", "N3s")
SEEDLESS = ("identity", "N9c")  # deterministic: seed 0 only
SWAPS_PER_EDGE = 10
MAX_PASSES = 2000
SETTLED = 0.01
N3S_PLACEHOLDER = (
    "N3s reduces to N3t with body sides fixed: the receptive-field bins and the column windows are "
    "placeholders in input map 68d9cf1e77830221, so VPN output edges swap within (VPN type, side, post "
    "type, side) blocks only"
)
COLUMN_OFFSET = "pooled: the column windows are placeholders in input map 68d9cf1e77830221"


@dataclass(frozen=True)
class Instance:
    """The rewired core edges (source neuron indices) with their rescaled signed weights; for N9c the
    blocks between groups (``pre``, ``post`` index groups, ``count`` the mean count per neuron pair)."""

    rung: str
    seed: int
    pre: np.ndarray
    post: np.ndarray
    count: np.ndarray
    weight: np.ndarray
    info: dict
    groups: np.ndarray | None = None  # N9c only: (n, 2) group per neuron; pre and post index groups


def generator_version(rung: str) -> str:
    """The generator version of ``rung`` (part of the instance id)."""
    return RUNG_VERSIONS.get(rung, GENERATOR_VERSION)


def member(sorted_keys: np.ndarray, q: np.ndarray) -> np.ndarray:
    pos = np.minimum(np.searchsorted(sorted_keys, q), len(sorted_keys) - 1)
    return sorted_keys[pos] == q if len(sorted_keys) else np.zeros(len(q), bool)


def clashes(p, q, fixed_keys, n) -> np.ndarray:
    """True for pairs that are self-loops, hold a fixed edge or repeat an earlier pair."""
    k = p.astype(np.int64) * n + q
    first = np.zeros(len(k), bool)
    first[np.unique(k, return_index=True)[1]] = True
    return (p == q) | member(fixed_keys, k) | ~first


def settled(retained: list[float]) -> bool:
    w = max(1, -(-len(retained) // 10))
    return len(retained) > w and abs(retained[-1] - retained[-1 - w]) < SETTLED


def swappable(pre, post, block, n) -> np.ndarray:
    """True for edges in blocks with at least two distinct pre- and two distinct postsynaptic neurons."""
    ok = np.ones(len(block), bool)
    for x in (pre, post):
        ok &= np.bincount(np.unique(block.astype(np.int64) * n + x) // n)[block] >= 2
    return ok


def swap(pre, post, block, fixed_keys, n, rng) -> tuple[np.ndarray, dict]:
    """Double-edge swaps within blocks; no self-loops or multi-edges (also against ``fixed_keys``)."""
    post = post.copy()
    base = pre.astype(np.int64) * n
    ref = np.sort(base + post)
    eligible = int(swappable(pre, post, block, n).sum())
    retained: list[float] = []
    accepted = 0
    while len(retained) < MAX_PASSES and not (accepted >= SWAPS_PER_EDGE * eligible and settled(retained)):
        cur = np.sort(base + post)
        r = rng.integers(0, 2**32, size=len(post), dtype=np.int64)
        order = np.argsort((block.astype(np.int64) << 32) | r, kind="stable")
        m = len(order) // 2 * 2
        i, j = order[0:m:2], order[1:m:2]
        same = block[i] == block[j]
        i, j = i[same], j[same]
        a, b, c, d = pre[i], post[i], pre[j], post[j]
        k1, k2 = a.astype(np.int64) * n + d, c.astype(np.int64) * n + b
        ok = (a != c) & (b != d) & (a != d) & (c != b) & (rng.random(len(i)) < 0.5)
        for k in (k1, k2):
            ok &= ~member(cur, k) & ~member(fixed_keys, k)
        new = np.concatenate([k1[ok], k2[ok]])
        _, inv, cnt = np.unique(new, return_inverse=True, return_counts=True)
        dup = cnt[inv] > 1
        idx = np.flatnonzero(ok)[~(dup[: ok.sum()] | dup[ok.sum() :])]
        post[i[idx]], post[j[idx]] = d[idx], b[idx]
        accepted += len(idx)
        retained.append(float(member(ref, base + post).mean()))
    info = {
        "passes": len(retained),
        "swappable_edges": eligible,
        "accepted_swaps": accepted,
        "accepted_swaps_per_swappable_edge": accepted / max(eligible, 1),
        "swaps_per_edge_target": SWAPS_PER_EDGE,
        "settled": settled(retained),
        "retained_by_pass": retained,
    }
    return post, info


def pair_blocks(pre_label, post_label, sign, pre, post) -> np.ndarray:
    """Block id per edge: (pre label, presynaptic sign, post label), labels per neuron (ints)."""
    pre_code = pre_label * 2 + (sign < 0)
    k = pre_code[pre] * (post_label.max() + 1) + post_label[post]
    return np.unique(k, return_inverse=True)[1].astype(np.int64)


def labels(*cols) -> np.ndarray:
    """One int label per neuron for each distinct combination of ``cols`` (missing values a label)."""
    s = pd.Series([""] * len(cols[0]), dtype=object)
    for c in cols:
        s = s + "|" + pd.Series(np.asarray(c, dtype=object)).fillna("?").astype(str).to_numpy()
    return s.factorize()[0].astype(np.int64)


def type_label(nb) -> np.ndarray:
    """(type, side); untyped neurons are singletons, a missing side is its own label."""
    t = nb["type"].astype(object)
    t = t.where(t.notna(), "#" + nb["neuron_id"].astype(str))
    return (t + "|" + nb["side"].astype(object).fillna("?")).factorize()[0].astype(np.int64)


def distances(n, pre, post, core, sources) -> np.ndarray:
    """Shortest-path length from ``sources`` over the edges with both ends in the core; -1 if unreachable."""
    keep = core[pre] & core[post]
    g = sp.csr_matrix((np.ones(int(keep.sum())), (pre[keep], post[keep])), shape=(n, n))
    d = csgraph.dijkstra(g, indices=np.flatnonzero(sources), unweighted=True, min_only=True)
    return np.where(np.isfinite(d), d, -1).astype(np.int64)


def path_distances(src: Source, pre, post) -> tuple[np.ndarray, np.ndarray]:
    """(distance from the VPNs, distance to the DN pool) per neuron on the fixed edges plus (pre, post)."""
    e = ~src.rewirable
    p, q = np.concatenate([src.pre[e], pre]), np.concatenate([src.post[e], post])
    nb = src.neurons
    core = nb["core"].to_numpy()
    d_in = distances(src.n, p, q, core, nb["vpn"].to_numpy())
    d_dn = distances(src.n, q, p, core, nb["dn"].to_numpy())
    return d_in, d_dn


def rung_blocks(src: Source, rung: str, pre, post) -> np.ndarray:
    """Swap blocks of a swap rung for the edges (pre, post); N4 and N4s classes from the source's distances.

    Side relations (N3c, N3t, N4s) are kept by fixing both sides: a swap that keeps the side relation of
    both new edges needs the two presynaptic and the two postsynaptic neurons each on one side.
    """
    nb = src.neurons
    sign = nb["sign"].to_numpy().astype(np.int64)
    if rung == "N1":
        return (sign[pre] < 0).astype(np.int64)
    if rung in ("N4", "N4s"):
        d_in, d_dn = path_distances(src, src.pre[src.rewirable], src.post[src.rewirable])
        lab = labels(d_in, d_dn, nb["side"]) if rung == "N4s" else labels(d_in, d_dn)
        return pair_blocks(lab, lab, sign, pre, post)
    if rung == "N3c":
        lab = labels(nb["coarse_class"], nb["side"])
        return pair_blocks(lab, lab, sign, pre, post)
    lab = type_label(nb)
    if rung == "N3s" and "rf_bin" in nb:  # VPN output edges also within a receptive-field bin
        return pair_blocks(labels(lab, nb["rf_bin"]), lab, sign, pre, post)
    if rung in ("N3t", "N3s"):  # N3s without bins (placeholder in the input map) is N3t
        return pair_blocks(lab, lab, sign, pre, post)
    raise ValueError(f"{rung} is not a swap rung")


def n9_groups(src: Source) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron its N9 group as presynaptic (type, side, sign) and postsynaptic (type, side) end; -1 for
    neurons that cannot be that end of a rewirable edge (outside the core; VPNs as postsynaptic)."""
    nb = src.neurons
    core, vpn = nb["core"].to_numpy(), nb["vpn"].to_numpy()
    lab = type_label(nb)
    gp = np.where(core, lab * 2 + (nb["sign"].to_numpy() < 0), -1)
    gq = np.where(core & ~vpn, lab, -1)
    return gp, gq


def _members(g: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(neurons sorted by group, start of each group, size of each group) for groups 0..max."""
    order = np.argsort(g, kind="stable")
    order = order[g[order] >= 0]
    size = np.bincount(g[order], minlength=g.max() + 1)
    return order, np.concatenate([[0], np.cumsum(size)[:-1]]), size


def n9_blocks(src: Source, pre, post, count):
    """Per (pre group, post group) block: the groups, edge count, total count; and each edge's block."""
    gp, gq = n9_groups(src)
    k = gp[pre].astype(np.int64) * (gq.max() + 1) + gq[post]
    keys, inv, edges = np.unique(k, return_inverse=True, return_counts=True)
    total = np.bincount(inv, weights=count.astype(float))
    return gp, gq, keys // (gq.max() + 1), keys % (gq.max() + 1), edges, total, inv


def sample_n9(src: Source, pre, post, count, fixed_keys, rng):
    """N9: per block as many distinct pairs as the source's edges, drawn uniformly from the block's
    pre x post neurons (no self-loops, no pair that holds a fixed edge), each with the block-mean count.
    Dense blocks (at most four pairs per edge) take a random subset of their enumerated free pairs; a dense
    block with fewer free pairs than edges keeps its source edges (reported). Sparse blocks redraw clashes."""
    n = src.n
    gp, gq, bp, bq, e, total, inv = n9_blocks(src, pre, post, count)
    mp, sp_, np_ = _members(gp)
    mq, sq, nq = _members(gq)
    size = np_[bp] * nq[bq]

    def pair(b, u):
        """The u-th (pre, post) neuron pair of block b, pairs in row-major order."""
        return mp[sp_[bp[b]] + u // nq[bq[b]]], mq[sq[bq[b]] + u % nq[bq[b]]]

    dense = size <= 4 * e
    b = np.repeat(np.flatnonzero(dense), size[dense])
    a, c = pair(b, np.arange(len(b)) - np.repeat(np.cumsum(size[dense]) - size[dense], size[dense]))
    free = (a != c) & ~member(fixed_keys, a.astype(np.int64) * n + c)
    kept = dense & (np.bincount(b[free], minlength=len(e)) < e)
    take = free & ~kept[b]
    b, a, c = b[take], a[take], c[take]
    o = np.lexsort((rng.random(len(b)), b))
    b, a, c = b[o], a[o], c[o]
    pick = np.arange(len(b)) - np.searchsorted(b, b) < e[b]  # the first e of each block
    stay = kept[inv]

    slot = np.repeat(np.flatnonzero(~dense), e[~dense])
    p_new = np.empty(len(slot), np.int64)
    q_new = np.empty(len(slot), np.int64)
    bad = np.ones(len(slot), bool)
    for _ in range(MAX_PASSES):
        if not bad.any():
            break
        s = slot[bad]
        p_new[bad], q_new[bad] = pair(s, (rng.random(len(s)) * size[s]).astype(np.int64))
        bad = clashes(p_new, q_new, fixed_keys, n)
    if bad.any():
        raise RuntimeError(f"N9: {int(bad.sum())} pairs not placed after {MAX_PASSES} rounds")

    p = np.concatenate([a[pick], pre[stay], p_new])
    q = np.concatenate([c[pick], post[stay], q_new])
    blk = np.concatenate([b[pick], inv[stay], slot])
    info = {
        "blocks": len(e),
        "blocks_kept_too_full": int(kept.sum()),
        "edges_in_kept_blocks": int(stay.sum()),
        "column_offset": COLUMN_OFFSET,
    }
    return p, q, (total / e)[blk], info


def compress_n9(src: Source, pre, post, count) -> tuple[np.ndarray, ...]:
    """Compressed N9: one unit per (type, side[, sign]) group; per block the mean count per neuron pair,
    the block's total over |pre group| x |post group| (self pairs included). Returns (pre group, post
    group, mean per pair, groups as (n, 2) array)."""
    gp, gq, bp, bq, _, total, _ = n9_blocks(src, pre, post, count)
    np_ = np.bincount(gp[gp >= 0], minlength=gp.max() + 1)
    nq = np.bincount(gq[gq >= 0], minlength=gq.max() + 1)
    return bp, bq, total / (np_[bp] * nq[bq]), np.stack([gp, gq], axis=1)


def random_reservoir(pre, post, count, sign, fixed_keys, n, rng):
    """N5: per sign a random graph on the sending and receiving neurons, counts permuted."""
    out = []
    for s in (1, -1):
        m = sign[pre] == s
        senders, receivers = np.unique(pre[m]), np.unique(post[m])
        e = int(m.sum())
        p_new = rng.choice(senders, e)
        q_new = np.concatenate([receivers, rng.choice(receivers, e - len(receivers))])
        bad = clashes(p_new, q_new, fixed_keys, n)
        while bad.any():
            p_new[bad] = rng.choice(senders, int(bad.sum()))
            bad = clashes(p_new, q_new, fixed_keys, n)
        out.append((p_new, q_new, rng.permutation(count[m])))
    (p1, q1, c1), (p2, q2, c2) = out
    return np.concatenate([p1, p2]), np.concatenate([q1, q2]), np.concatenate([c1, c2])


def in_strength(n, sign, pre, post, w) -> np.ndarray:
    """(n, 2) summed |w| into each neuron from excitatory (column 0) and inhibitory (column 1) neurons."""
    k = post.astype(np.int64) * 2 + (sign[pre] < 0)
    return np.bincount(k, weights=np.abs(w), minlength=2 * n).reshape(n, 2)


def rescale(n, sign, ref, pre, post, count) -> np.ndarray:
    """Signed weights with each neuron's input per sign rescaled to ``ref`` = (pre, post, count); input of
    a sign the neuron had none of keeps factor 1 (arises under N9 only)."""
    target = in_strength(n, sign, *ref).ravel()
    now = in_strength(n, sign, pre, post, count).ravel()
    k = post.astype(np.int64) * 2 + (sign[pre] < 0)
    t = target[k]
    return sign[pre] * count * np.divide(t, now[k], out=np.ones(len(k)), where=t > 0)


def generate(src: Source, rung: str, seed: int) -> Instance:
    """One instance of ``rung`` from ``src``; bit-identical for the same source, version and seed."""
    if rung not in RUNGS:
        raise ValueError(f"rung {rung!r}: one of {RUNGS}")
    rng = np.random.default_rng([seed, zlib.crc32(rung.encode())])
    e = src.rewirable
    pre, post, count = src.pre[e], src.post[e], src.count[e].astype(np.int64)
    sign = src.neurons["sign"].to_numpy().astype(np.int64)
    fixed = np.sort(src.pre[~e].astype(np.int64) * src.n + src.post[~e])
    info: dict = {}
    if rung in SWAP_RUNGS:
        post, info = swap(pre, post, rung_blocks(src, rung, pre, post), fixed, src.n, rng)
        if rung == "N3s":
            info["receptive_field_bins"] = "rf_bin" in src.neurons
            if not info["receptive_field_bins"]:
                info["placeholder"] = N3S_PLACEHOLDER
        if rung == "N3c":
            info["classes_sha256"] = sha256_hex(canonical_json(src.neurons["coarse_class"].tolist()))
    elif rung == "N5":
        pre, post, count = random_reservoir(pre, post, count, sign, fixed, src.n, rng)
    elif rung == "N2":
        count = count.copy()
        for s in (1, -1):
            m = sign[pre] == s
            count[m] = rng.permutation(count[m])
    elif rung == "N9":
        pre, post, count, info = sample_n9(src, pre, post, count, fixed, rng)
    elif rung == "N9c":
        pre, post, count, groups = compress_n9(src, pre, post, count)
        info = {"column_offset": COLUMN_OFFSET}
        return Instance(rung, seed, pre, post, count, np.where(pre % 2, -1, 1) * count, info, groups)
    weight = rescale(src.n, sign, (src.pre[e], src.post[e], src.count[e]), pre, post, count)
    order = np.lexsort((post, pre))
    return Instance(rung, seed, pre[order], post[order], count[order], weight[order], info)
