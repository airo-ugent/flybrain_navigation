"""Validators of docs/06 section 5 for every rung.

What a rung keeps is checked exactly and a failure raises :class:`LadderInvariantError`; how much it
changes is reported (docs/04 E2 change checks: N5 degree correlation; N1, N4 and N4s at least 95% of edges
differ; N3c at least 90% of the edges its blocks let change (PI decision 2 of 2026-10-12, :mod:`.blockcheck`;
the absolute share, the block cap and the chance level beside it), N3t and N3s at least 90% of edges between
multi-neuron types; N2 the input-strength correlation; N9 and N9c the floor share only). Under PI decision
14 of 2026-10-12 the edges-changed check is a gate for N1, N4 and N4s and is "reported, not a gate" for
the type-level rungs (N3c, N3s, N3t), whose validity is the 30% floor; each check carries its ``role``.
N9 reports the neurons its sampling left without input of a sign they had, and N9c names the per-neuron
in-strength check it skips (units are groups). The fixed edges, the frozen interface among them, come from
the source unchanged, and the source has checked the interface, the input-map hashes (VPN set, DN pool,
receptive-field-bin placeholder) and the neuron set on load.
"""

from __future__ import annotations

import numpy as np

from .blockcheck import max_changed_share
from .rewire import (
    SWAP_RUNGS,
    SWAPS_PER_EDGE,
    Instance,
    in_strength,
    member,
    n9_blocks,
    path_distances,
    rung_blocks,
)
from .source import Source

N1_MIN_CHANGED = 0.95
N3_MIN_CHANGED = 0.90
TYPE_LEVEL = ("N3c", "N3s", "N3t")  # PI decision 14: their edges-changed check is no gate
GATE_RUNGS = ("N1", "N4", "N4s")  # their edges-changed check is a gate (N1_MIN_CHANGED)


def check_role(rung: str) -> str | None:
    """Role of ``rung``'s edges-changed check: a gate (N1, N4, N4s), reported only (the type-level rungs),
    or None (no edges-changed check)."""
    if rung in TYPE_LEVEL:
        return "reported, not a gate"
    if rung in GATE_RUNGS:
        return "gate"
    return None


class LadderInvariantError(ValueError):
    """An instance breaks an invariant of its rung; it must not be written or used."""


def edge_and_synapse_shares(ref: tuple, inst: tuple, n: int) -> tuple[float, float]:
    """(share of edges not in the reference, half the L1 distance of the count matrices over the total)."""
    rk = ref[0].astype(np.int64) * n + ref[1]
    k = inst[0].astype(np.int64) * n + inst[1]
    if not len(rk):
        return 0.0, 0.0
    edges = 1.0 - float(member(np.sort(rk), k).mean())
    keys, inv = np.unique(np.concatenate([rk, k]), return_inverse=True)
    diff = np.bincount(inv, weights=np.concatenate([-ref[2], inst[2]]).astype(float), minlength=len(keys))
    return edges, float(np.abs(diff).sum() / (2 * ref[2].sum()))


def _pairs(*cols) -> np.ndarray:
    """Rows of ``cols`` sorted lexicographically (a multiset to compare)."""
    a = np.stack([np.asarray(c, dtype=np.int64) for c in cols], axis=1)
    return a[np.lexsort(a.T[::-1])]


def validate(src: Source, inst: Instance) -> dict:
    """Check ``inst`` against ``src``; return the report (checks passed, change shares, notes)."""
    checks: dict[str, bool] = {}

    def need(name: str, ok) -> None:
        checks[name] = bool(ok)
        if not ok:
            raise LadderInvariantError(f"{inst.rung} seed {inst.seed}: {name}")

    if inst.rung == "N9c":
        measures = validate_compressed(src, inst, need)
    else:
        check_invariants(src, inst, need)
        measures = change_report(src, inst)
    return {"rung": inst.rung, "seed": inst.seed, "checks": checks, **measures}


def check_invariants(src: Source, inst: Instance, need) -> None:
    """What the rung keeps, each through ``need`` (which raises on failure)."""
    nb, n, e, rung = src.neurons, src.n, src.rewirable, inst.rung
    sign = nb["sign"].to_numpy().astype(np.int64)
    core, vpn = nb["core"].to_numpy(), nb["vpn"].to_numpy()
    rp, rq, rc = src.pre[e], src.post[e], src.count[e].astype(np.int64)
    p, q, c = inst.pre, inst.post, inst.count
    keys = p.astype(np.int64) * n + q
    fixed = np.sort(src.pre[~e].astype(np.int64) * n + src.post[~e])
    need("edge count kept", len(p) == len(rp))
    need("only core edges from the VPN axons onward", (core[p] & core[q] & ~vpn[q]).all())
    need("no multi-edges", len(np.unique(keys)) == len(keys) and not member(fixed, keys).any())
    need("no new self-loops", (p == q).sum() <= (rp == rq).sum())
    need("weights carry the presynaptic sign", (np.sign(inst.weight) == sign[p]).all())
    if rung == "N9":
        _, _, bp, bq, edges, total, _ = n9_blocks(src, rp, rq, rc)
        _, _, ip, iq, iedges, itotal, inv = n9_blocks(src, p, q, c)
        need(
            "edges per (type, side, sign, type, side) block kept",
            np.array_equal(np.stack([bp, bq, edges]), np.stack([ip, iq, iedges])),
        )
        need("block totals kept", np.allclose(itotal, total, rtol=1e-9, atol=0))
        need("every edge carries its block-mean count", np.allclose(c, total[inv] / edges[inv], rtol=1e-12))
    else:
        need(
            "counts travel with their edges (multiset per sign)",
            np.array_equal(_pairs(sign[rp], rc), _pairs(sign[p], c)),
        )
    target, now = in_strength(n, sign, rp, rq, rc), in_strength(n, sign, p, q, inst.weight)
    both = (target > 0) == (now > 0)
    need("in-strength per sign kept", np.allclose(now[both], target[both], rtol=1e-9, atol=0))
    if rung != "N9":
        need("every neuron keeps input of each sign it had and no other", both.all())
    if rung == "identity":
        need("identity is the source", np.array_equal(_pairs(p, q, c), _pairs(rp, rq, rc)))
        need("identity weights are sign times count", np.array_equal(inst.weight, sign[p] * c))
    if rung == "N2":
        need("edge set is the source's", np.array_equal(_pairs(p, q), _pairs(rp, rq)))
    if rung in SWAP_RUNGS:
        need("out-degree kept", np.array_equal(np.bincount(p, minlength=n), np.bincount(rp, minlength=n)))
        inh, rinh = sign[p] < 0, sign[rp] < 0
        need(
            "in-degree per sign kept",
            np.array_equal(
                np.bincount(2 * q + inh, minlength=2 * n), np.bincount(2 * rq + rinh, minlength=2 * n)
            ),
        )
        need("each edge keeps its presynaptic neuron and count", np.array_equal(_pairs(rp, rc), _pairs(p, c)))
        g = inst.info
        need(
            f"at least {SWAPS_PER_EDGE} accepted swaps per swappable edge (docs/04 E2)",
            g.get("accepted_swaps", 0) >= SWAPS_PER_EDGE * g.get("swappable_edges", 1),
        )
    if rung in SWAP_RUNGS[1:]:
        b = rung_blocks(src, rung, np.concatenate([rp, p]), np.concatenate([rq, q]))
        need(
            "edges and counts per block kept",
            np.array_equal(_pairs(b[: len(rp)], rc), _pairs(b[len(rp) :], c)),
        )
    if rung in ("N4", "N4s"):
        d_ref, d_now = path_distances(src, rp, rq), path_distances(src, p, q)
        need("distance from the VPNs kept for every neuron", np.array_equal(d_ref[0], d_now[0]))
        need("distance to the DN pool kept for every neuron", np.array_equal(d_ref[1], d_now[1]))
    if rung == "N5":
        for s in (1, -1):
            need(
                f"receivers of sign {s:+d} kept",
                np.array_equal(np.unique(q[sign[p] == s]), np.unique(rq[sign[rp] == s])),
            )


def change_report(src: Source, inst: Instance) -> dict:
    """How much the rung changes: edge and synapse shares, the rung's change check, N9's undefined
    in-strengths."""
    nb, n, e, rung = src.neurons, src.n, src.rewirable, inst.rung
    sign = nb["sign"].to_numpy().astype(np.int64)
    core, vpn = nb["core"].to_numpy(), nb["vpn"].to_numpy()
    rp, rq, rc = src.pre[e], src.post[e], src.count[e].astype(np.int64)
    p, q, c = inst.pre, inst.post, inst.count
    edges, syn = edge_and_synapse_shares((rp, rq, rc), (p, q, c), n)
    vo, rvo = vpn[p], vpn[rp]
    vpn_edges, vpn_syn = edge_and_synapse_shares((rp[rvo], rq[rvo], rc[rvo]), (p[vo], q[vo], c[vo]), n)
    factor = inst.weight / (sign[p] * c)
    report: dict = {
        "core_edges": len(p),
        "edges_changed": edges,
        "synapses_changed": syn,
        "vpn_output_edges": int(vo.sum()),
        "vpn_output_edges_changed": vpn_edges,
        "vpn_output_synapses_changed": vpn_syn,
        "weight_factor_range": [float(factor.min()), float(factor.max())],
        "generation": inst.info,
    }
    if rung == "N9":
        target, now = in_strength(n, sign, rp, rq, rc), in_strength(n, sign, p, q, inst.weight)
        lost, gained = (target > 0) & (now == 0), (target == 0) & (now > 0)
        report["in_strength_undefined"] = {
            "neurons_without_sampled_input_of_a_sign_they_had": lost.sum(axis=0).tolist(),
            "neurons_with_sampled_input_of_a_sign_they_had_none_of": gained.sum(axis=0).tolist(),
            "input_share_lost": float(target[lost].sum() / target.sum()),
            "input_share_gained_at_factor_1": float(now[gained].sum() / target.sum()),
            "columns": "excitatory, inhibitory",
        }
    if rung in GATE_RUNGS:
        report["change_check"] = {
            "edges_changed_min": N1_MIN_CHANGED,
            "passed": edges >= N1_MIN_CHANGED,
            "role": check_role(rung),
        }
    if rung == "N3c":
        cap = max_changed_share(src, rung)
        relative = edges / cap["max_changed_share"]
        report["change_check"] = {
            "edges_changed": edges,
            "max_changed_share": cap["max_changed_share"],
            "chance_changed_share": cap["chance_changed_share"],
            "relative": relative,
            "relative_min": N3_MIN_CHANGED,
            "passed": relative >= N3_MIN_CHANGED,
            "role": check_role(rung),
            "rule": "edges changed over the most the (class, side, sign, class, side) blocks permit",
        }
    if rung in ("N3t", "N3s"):
        t = nb["type"]
        multi = t.map(t.value_counts()).fillna(1).to_numpy() > 1
        mm, rmm = multi[p] & multi[q], multi[rp] & multi[rq]
        share, _ = edge_and_synapse_shares((rp[rmm], rq[rmm], rc[rmm]), (p[mm], q[mm], c[mm]), n)
        report["change_check"] = {
            "edges_between_multi_neuron_types": int(mm.sum()),
            "changed": share,
            "changed_min": N3_MIN_CHANGED,
            "passed": share >= N3_MIN_CHANGED,
            "role": check_role(rung),
        }
        report["untyped_core_neurons"] = int((nb["type"].isna() & nb["core"]).sum())
        if "placeholder" in inst.info:
            report["note"] = inst.info["placeholder"]
    if rung == "N2":
        a, b = in_strength(n, sign, rp, rq, rc), in_strength(n, sign, p, q, c)
        has = a.sum(axis=1) > 0
        report["change_check"] = {
            "input_strength_pearson_before_rescaling": float(
                np.corrcoef(a[has].ravel(), b[has].ravel())[0, 1]
            )
        }
    if rung == "N5":
        deg = {}
        for name, a, ra in (("out", p, rp), ("in", q, rq)):
            x, y = np.bincount(ra, minlength=n)[core], np.bincount(a, minlength=n)[core]
            deg[f"{name}_degree_pearson"] = float(np.corrcoef(x, y)[0, 1])
        inh = sign[p] < 0
        report["change_check"] = {
            **deg,
            "density": len(p) / float(core.sum()) ** 2,
            "inhibitory_edge_share": float(inh.mean()),
            "inhibitory_synapse_share": float(c[inh].sum() / c.sum()),
        }
    return report


def validate_compressed(src: Source, inst: Instance, need) -> dict:
    """Compressed N9: checks the source's groups and blocks, block totals reproduced and signs per group;
    returns the block counts."""
    e = src.rewirable
    gp, gq, bp, bq, edges, total, _ = n9_blocks(src, src.pre[e], src.post[e], src.count[e])
    need("groups are the source's", np.array_equal(inst.groups, np.stack([gp, gq], axis=1)))
    need("blocks are the source's", np.array_equal(inst.pre, bp) and np.array_equal(inst.post, bq))
    size = np.bincount(gp[gp >= 0])[bp] * np.bincount(gq[gq >= 0])[bq]
    need("block totals reproduced", np.allclose(inst.count * size, total, rtol=1e-12, atol=0))
    need(
        "weights carry the presynaptic sign",
        np.array_equal(inst.weight, np.where(bp % 2, -1, 1) * inst.count),
    )
    return {
        "blocks": len(bp),
        "pre_groups": int(gp.max() + 1),
        "post_groups": int(gq.max() + 1),
        "dense_pairs": int(size.sum()),
        "source_edges": int(edges.sum()),
        "skipped": {
            "in-strength per sign kept": "units are groups: each group's in-strength per sign is kept"
        },
        "generation": inst.info,
    }
