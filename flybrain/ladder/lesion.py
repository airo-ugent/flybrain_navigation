"""N8: random whole-VPN-type lesions matched to a target set (docs/01 section 5.10, docs/06 section 5).

A random lesion is a set of whole VPN types outside the target and excluded sets. Per distance class to
the DN pool (a type's class: the lower median over its neurons of the shortest-path length to the pool on
the instance's core graph), its neuron count is within ``COUNT_TOL`` of the target set's; its total
out-strength (synapses on the types' core output edges) is within ``OUT_TOL`` of the target's [design].
Types are drawn in random order and kept while they fit under the upper count bound until the lower bound
is reached; a draw that misses either bound is redrawn. Matching type by type is not possible for the
large loom types (no VPN type within 10% of their neuron counts at their out-strength), hence the set.
The table is built per instance, so the connectome's lesions are drawn as each instance's are.

Applying a lesion (docs/04 E5: it clamps neurons at rest): the lesioned neurons' outgoing weights are
zeroed. With no gap junctions in the core, a neuron at rest acts on the rest only through its outgoing
synapses, so this is the clamp for every other neuron; the lesioned neurons' own spikes are discarded
by the caller (they read 0). Their incoming edges and front-end currents stay, unused. A lesion is
identified by the SHA-256 of its neurons' sorted body ids.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .rewire import Instance, distances
from .source import Source

#: docs/04 E5 loom set; the LPTC set ("HS, VS and the other LPTCs", docs/05 4.1, types [verify]) is the
#: illustrative N8 list (H2, HS*, LPT*, VS*; docs/decisions/wp3-ladder-rungs.md), given in the run config.
LOOM_SET = ("LPLC1", "LC16", "LPLC2", "LC4")
COUNT_TOL = 0.10
OUT_TOL = 0.10
TRIES = 10_000


def vpn_types(src: Source, inst: Instance) -> pd.DataFrame:
    """Per typed VPN type: neurons, out-strength and DN distance class on the instance's graph."""
    if inst.groups is not None:
        raise ValueError(f"{inst.rung}: edges between groups, not neurons")
    nb = src.neurons
    fixed = ~src.rewirable
    pre = np.concatenate([src.pre[fixed], inst.pre])
    post = np.concatenate([src.post[fixed], inst.post])
    count = np.concatenate([src.count[fixed], inst.count]).astype(float)
    core, vpn = nb["core"].to_numpy(), nb["vpn"].to_numpy()
    d_dn = distances(src.n, post, pre, core, nb["dn"].to_numpy())
    keep = core[pre] & core[post] & vpn[pre]
    out = np.bincount(pre[keep], weights=count[keep], minlength=src.n)
    d = np.where(d_dn < 0, np.iinfo(np.int64).max, d_dn)
    t = pd.DataFrame({"type": nb["type"], "out": out, "d_dn": d})[vpn & nb["type"].notna().to_numpy()]
    g = t.groupby("type")
    return pd.DataFrame(
        {
            "neurons": g.size(),
            "out_strength": g["out"].sum(),
            "dn_distance_class": g["d_dn"].quantile(0.5, interpolation="lower").astype(np.int64),
        }
    ).reset_index()


def sample(
    table: pd.DataFrame, targets: list[str], rng: np.random.Generator, exclude=()
) -> tuple[list[str], int]:
    """One matched random lesion for the target set: (types, draws needed); ValueError after TRIES."""
    t = table.set_index("type")
    goal, pool = t.loc[targets], t[~t.index.isin([*targets, *exclude])]
    for k in range(1, TRIES + 1):
        picks: list[str] = []
        for cls, g in goal.groupby("dn_distance_class"):
            want, have = g["neurons"].sum(), 0
            cand = pool[pool["dn_distance_class"] == cls]
            for i in rng.permutation(len(cand)):
                if have >= (1 - COUNT_TOL) * want:
                    break
                if have + cand["neurons"].iloc[i] <= (1 + COUNT_TOL) * want:
                    picks.append(cand.index[i])
                    have += cand["neurons"].iloc[i]
            if have < (1 - COUNT_TOL) * want:
                break
        else:
            out, target_out = pool.loc[picks, "out_strength"].sum(), goal["out_strength"].sum()
            if abs(out - target_out) <= OUT_TOL * target_out:
                return picks, k
    raise ValueError(f"no matched lesion for {targets} in {TRIES} draws")


def stored(src: Source, doc: dict, edges: pd.DataFrame) -> Instance:
    """The Instance of a stored instance (``flybrain.ladder.instance.read``), in source neuron indices."""
    ids = pd.Index(src.neurons["neuron_id"])
    pre, post = ids.get_indexer(edges["pre"]), ids.get_indexer(edges["post"])
    if (pre < 0).any() or (post < 0).any():
        raise ValueError(f"{doc['rung']} seed {doc['seed']}: edges outside the source")
    return Instance(
        doc["rung"], doc["seed"], pre, post, edges["count"].to_numpy(), edges["weight"].to_numpy(), {}
    )


def mask(types: pd.Series, lesioned) -> np.ndarray:
    """Neurons whose type is lesioned (``types`` in core order, NaN where a neuron may not be lesioned)."""
    m = types.isin(lesioned).to_numpy()
    missing = set(lesioned) - set(types[m])
    if missing:
        raise ValueError(f"no neuron of type {sorted(missing)}")
    return m


def mask_sha256(ids: np.ndarray, m: np.ndarray) -> str:
    """The lesion's identity: SHA-256 of the lesioned neurons' sorted body ids (little-endian int64)."""
    return hashlib.sha256(np.sort(ids[m]).astype("<i8").tobytes()).hexdigest()


def silence(w: sp.csr_matrix, m: np.ndarray) -> sp.csr_matrix:
    """Pre x post weights with the outgoing weights of the neurons ``m`` zeroed (explicit zeros dropped)."""
    out = sp.csr_matrix(sp.diags((~m).astype(w.dtype)) @ w)
    out.eliminate_zeros()
    return out
