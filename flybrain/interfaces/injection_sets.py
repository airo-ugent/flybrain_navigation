"""Encoder injection sets and their random families (docs/05 sections 3.2 to 3.4; docs/04 E2 and E6).

An injection set is a table of (``neuron_id``, ``signal``): each neuron receives the named column of an
encoder's signal table (flybrain/interfaces/range_encoders.py), so one signal table drives RE1, RE2 and
every REr draw. Signals are ``size/<eye>`` and ``speed/<eye>`` for RE1 (LPLC2 carries angular size,
LC4 angular velocity; the eye is the neuron's side) and ``S<q>/<sensor>`` for RE2. Every set is hashed
(SHA-256 of its canonical JSON).

RE2 targets (docs/05 3.3), from male-cns annotations, never from connectivity: S0 the JO subgroups C and E
(types ``JO-C*``, ``JO-E*``), both antennae; S1 and S7 the left and right foreleg bristle afferents
(``mechanosensory bristle``, entry nerve ProLN, by root side), S2 and S6 the midleg ones (MesoLN), S3 and
S5 the hindleg ones (MetaLN); S4 (abdominal bristles) is empty: male-cns v1.0 annotates no abdominal
bristle afferents (its abdominal-nerve afferents are ``unknown_sensory``) [stand-in: open]. Within a
sector, afferents alternate lidar, sonar in bodyId order.

REr (docs/05 3.4): each draw replaces every target neuron by a random neuron of the pool in the same
stratum: distance class to the DN pool (1, 2, 3, >= 4, unreachable, as the N8 lesions' classes), for RE1
also to DNp01, and out-degree decile (over pool and targets), all on the original graph; drawn without
replacement, so the count matches exactly. A drawn RE1 neuron keeps its target's channel through its own
eye; a drawn RE2 neuron keeps its target's sector and sensor. REr-1 draws from VPNs outside the
looming-selective and pursuit types, REr-2 from non-visual sensory afferents; both exclude every other
input-map neuron (the DN pool and the other encoder's targets).

The H2 floor per injection set (docs/04 E2): the changed share of the (set x DN) effective weight of the
ladder floor code, against the connectome.
"""

from __future__ import annotations

import zlib
from dataclasses import replace

import numpy as np
import pandas as pd

from flybrain.config import canonical_json, sha256_hex
from flybrain.ladder.floor import changed_share, effective_weight
from flybrain.ladder.rewire import distances

LOOMING = ("LPLC1", "LPLC2", "LC4", "LC16")
PURSUIT = ("LC10_unclear", "LC10a", "LC10b", "LC10c-1", "LC10c-2", "LC10d", "LC10e", "LoVP92")  # [stand-in]
RE1_CHANNEL = {"LPLC2": "size", "LC4": "speed"}
LEG_NERVE = {"S1": ("ProLN", "L"), "S7": ("ProLN", "R"), "S2": ("MesoLN", "L"), "S6": ("MesoLN", "R"),
             "S3": ("MetaLN", "L"), "S5": ("MetaLN", "R")}  # fmt: skip
SENSORS = ("lidar", "sonar")
DRAWS_OPEN_LOOP = 99
UNREACHABLE = 0  # distance class of neurons with no path to the sources


def sha256(s: pd.DataFrame) -> str:
    """Hash of an injection set: canonical JSON of its (neuron_id, signal) rows in neuron order."""
    s = s.sort_values("neuron_id")
    return sha256_hex(
        canonical_json([[int(i), str(g)] for i, g in zip(s["neuron_id"], s["signal"], strict=True)])
    )


def re1_targets(vpn: pd.DataFrame) -> pd.DataFrame:
    """LPLC2 (size) and LC4 (speed) neurons of the input map's VPN table, each through its side's eye."""
    t = vpn[vpn["type"].isin(list(RE1_CHANNEL)) & vpn["side"].isin(["L", "R"])]
    return pd.DataFrame(
        {
            "neuron_id": t["neuron_id"].to_numpy(np.int64),
            "signal": t["type"].map(RE1_CHANNEL) + "/" + t["side"],
        }
    ).sort_values("neuron_id", ignore_index=True)


def re2_targets(ann: pd.DataFrame) -> pd.DataFrame:
    """RE2 afferents per sector from the annotation table (bodyId, type, subclass, entryNerve, rootSide)."""
    bristle = ann["subclass"] == "mechanosensory bristle"
    sel = {"S0": ann["type"].astype(str).str.match(r"JO-[CE]")}
    for q, (nerve, side) in LEG_NERVE.items():
        sel[q] = bristle & (ann["entryNerve"] == nerve) & (ann["rootSide"] == side)
    out = []
    for q, m in sel.items():
        ids = np.sort(ann.loc[m, "bodyId"].to_numpy(np.int64))
        sig = [f"{q}/{SENSORS[i % 2]}" for i in range(len(ids))]
        out.append(pd.DataFrame({"neuron_id": ids, "signal": sig}))
    return pd.concat(out).sort_values("neuron_id", ignore_index=True)


def distance_class(d: np.ndarray) -> np.ndarray:
    """Distance class: 1 (0 or 1 synapse), 2, 3, 4 (>= 4) or UNREACHABLE (distance -1)."""
    return np.where(d < 0, UNREACHABLE, np.clip(d, 1, 4))


def graph_features(src, dnp01: np.ndarray) -> pd.DataFrame:
    """Per core neuron on the original graph: DN-pool and DNp01 distance classes, out-degree to the core."""
    nb = src.neurons
    core = nb["core"].to_numpy()
    d_dn = distances(src.n, src.post, src.pre, core, nb["dn"].to_numpy())
    d_gf = distances(src.n, src.post, src.pre, core, dnp01)
    keep = core[src.pre] & core[src.post]
    out = np.bincount(src.pre[keep], minlength=src.n)
    f = pd.DataFrame(
        {"dn": distance_class(d_dn), "dnp01": distance_class(d_gf), "out_degree": out}, index=nb["neuron_id"]
    )
    return f[core]


def matched_draw(feat: pd.DataFrame, targets: np.ndarray, pool: np.ndarray, keys, rng) -> np.ndarray:
    """Drawn neuron per target (aligned with ``targets``): same stratum ``keys`` plus out-degree decile over
    pool and targets, without replacement; ValueError where a stratum's pool is too small."""
    both = feat.loc[np.concatenate([targets, pool])]
    both = both.assign(decile=pd.qcut(both["out_degree"].rank(method="first"), 10, labels=False))
    code = both.groupby([*keys, "decile"]).ngroup().to_numpy()
    t, p = code[: len(targets)], code[len(targets) :]
    drawn = np.empty(len(targets), np.int64)
    for c in np.unique(t):
        idx, cand = np.flatnonzero(t == c), pool[p == c]
        if len(cand) < len(idx):
            key = both.iloc[int(np.flatnonzero(code == c)[0])][[*keys, "decile"]].to_dict()
            raise ValueError(f"stratum {key}: {len(idx)} targets, {len(cand)} pool neurons")
        drawn[idx] = rng.choice(cand, len(idx), replace=False)
    return drawn


def family(
    name: str,
    targets: pd.DataFrame,
    feat: pd.DataFrame,
    pool: np.ndarray,
    keys,
    signal_of,
    seed: int,
    n: int = DRAWS_OPEN_LOOP,
) -> pd.DataFrame:
    """``n`` seeded draws of family ``name``: rows (draw, neuron_id, signal, target_id); ``signal_of(target
    signals, drawn ids)`` gives the drawn neurons' signals."""
    out = []
    for k in range(n):
        rng = np.random.default_rng([seed, zlib.crc32(name.encode()), k])
        ids = matched_draw(feat, targets["neuron_id"].to_numpy(), pool, keys, rng)
        sig = signal_of(targets["signal"].to_numpy(), ids)
        out.append(
            pd.DataFrame({"draw": k, "neuron_id": ids, "signal": sig, "target_id": targets["neuron_id"]})
        )
    return pd.concat(out, ignore_index=True)


def draw_hashes(draws: pd.DataFrame) -> list[str]:
    """SHA-256 of every draw's injection set, in draw order."""
    return [sha256(d) for _, d in draws.groupby("draw", sort=True)]


def set_effective_weight(src, inst, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(row neuron ids, (rows x DN) effective weight) of the neurons ``ids``: the floor code with them in
    place of the VPN rows, rows in neuron-index order."""
    m = src.neurons["neuron_id"].isin(ids).to_numpy()
    eff = effective_weight(replace(src, neurons=src.neurons.assign(vpn=m)), inst)
    return src.neurons["neuron_id"].to_numpy()[m], eff


def shares(
    ref: np.ndarray, eff: np.ndarray, rows: np.ndarray, sets: dict[str, np.ndarray]
) -> dict[str, float]:
    """Changed share per injection set (neuron ids) between two effective-weight matrices over ``rows``."""
    return {k: changed_share(ref[np.isin(rows, v)], eff[np.isin(rows, v)]) for k, v in sets.items()}
