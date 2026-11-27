"""The rewire source: male-cns v1.0, the frozen interface, the core and its rewirable edges (docs/05 4.1).

The core is every neuron that is neither an optic-lobe neuron nor a flyvis type (the VPN interface's
``source_class == "core"``; VPNs included). An edge is rewirable when both ends are core neurons, the
postsynaptic one is not a VPN and most of its synapses lie outside optic-lobe neuropils. Every other edge,
the frozen interface 530f2d2f9c466055 included, is fixed and kept as it is.

Ties (exactly half the synapses in optic-lobe neuropils) are in neither docs/05 set; the PI has not ruled
(docs/decisions/wp1-vpn-input-audit.md item 8), so both readings exist: ``ties_fixed`` (the interface takes
``>=``) and ``ties_rewired`` (rewirable means "core edge not in the interface").

The neuron table also carries the N3c class (docs/04 E2: the hemilineage, else the primary neuropil plus
the superclass), from annotation columns only, never from connectivity: ``itoleeHl`` (brain), else
``trumanHl`` (nerve cord), from the male-cns annotation table; the primary neuropil is the ROI with most
of the neuron's synapses in the neuropil counts 57b1a6a6983b20b2, its side suffix dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.feather as feather
import pyarrow.parquet as pq

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.malecns import ANNOTATIONS, DEFAULT_ROOT, load_malecns
from flybrain.connectome.neuropils import find_neuropil_counts
from flybrain.connectome.neuropils import load_manifest as load_counts_manifest
from flybrain.connectome.sources import DATA_ROOT
from flybrain.frontend.vpn_interface.build import load_interface
from flybrain.frontend.vpn_interface.build import verify as verify_interface
from flybrain.frontend.vpn_interface.types import classify_sources
from flybrain.interfaces import input_map

TIE_RULES = ("ties_fixed", "ties_rewired")
INPUT_MAP = DATA_ROOT / "derived" / "input_map" / "68d9cf1e77830221"
ANATOMY_SHA256 = "33fd758b455a82537d70ed532139bed61012f574af1a730ebf965f440641f6d0"
CALIBRATION_SHA256 = "c1d0ea745698e99d0c9709e8953d790bdd397d5b7f289ef375b8995536bb3bc2"
INTERFACE = DATA_ROOT / "derived" / "vpn_interface" / "530f2d2f9c466055"


# hemilineage values that name no hemilineage
NO_HEMILINEAGE = ("putative_primary", "primary", "no_lineage", "TBD")


@dataclass(frozen=True)
class Source:
    """Neurons (row = index: neuron_id, sign, type, side, core, vpn, dn, superclass, coarse_class); every
    edge, sorted (pre, post)."""

    neurons: pd.DataFrame
    pre: np.ndarray
    post: np.ndarray
    count: np.ndarray
    rewirable: np.ndarray
    hashes: dict[str, str]

    @property
    def n(self) -> int:
        return len(self.neurons)

    def sha256(self) -> str:
        return sha256_hex(canonical_json(self.hashes))


def rewirable_mask(core, vpn, pre, post, count, count_ol, tie_rule: str) -> np.ndarray:
    """Core edges from the VPN axons onward (docs/05 4.1), ties placed by ``tie_rule``."""
    if tie_rule not in TIE_RULES:
        raise ValueError(f"tie_rule {tie_rule!r}: one of {TIE_RULES}")
    core_edge = core[pre] & core[post] & ~vpn[post]
    outside = 2 * count_ol < count if tie_rule == "ties_fixed" else 2 * count_ol <= count
    return core_edge & outside


def coarse_class(hemilineage: pd.Series, neuropil: pd.Series, superclass: pd.Series) -> pd.Series:
    """N3c class: ``hl:<hemilineage>``, else ``np:<primary neuropil>|<superclass>``."""
    hl = hemilineage.astype(object)
    ok = hl.notna() & ~hl.isin(NO_HEMILINEAGE)
    fallback = "np:" + neuropil.astype(object).fillna("none") + "|" + superclass.astype(object).fillna("none")
    return ("hl:" + hl.astype(str)).where(ok, fallback)


def primary_neuropil(roi_counts: pd.DataFrame) -> pd.Series:
    """Per neuron_id the named ROI with most synapses (pre + post), side suffix dropped."""
    r = roi_counts[~roi_counts["roi"].astype(str).str.contains("unspecified")]
    r = r.assign(n=r["pre"] + r["post"], roi=r["roi"].astype(str).str.replace(r"\((L|R)\)$", "", regex=True))
    r = r.groupby(["neuron_id", "roi"], as_index=False)["n"].sum()
    r = r.sort_values(["neuron_id", "n", "roi"], ascending=[True, False, True], kind="stable")
    return r.drop_duplicates("neuron_id").set_index("neuron_id")["roi"]


def annotation_classes(ids: np.ndarray, superclass: pd.Series, counts_dir) -> pd.Series:
    """The N3c class of every neuron in ``ids`` (see :func:`coarse_class`)."""
    ann = feather.read_table(DEFAULT_ROOT / ANNOTATIONS, columns=["bodyId", "itoleeHl", "trumanHl"])
    ann = ann.to_pandas().drop_duplicates("bodyId").set_index("bodyId").reindex(ids)
    brain = ann["itoleeHl"].astype(object)
    hl = brain.where(brain.notna() & ~brain.isin(NO_HEMILINEAGE), ann["trumanHl"].astype(object))
    neuropil = primary_neuropil(pq.read_table(counts_dir / "neuron_roi_counts.parquet").to_pandas()).reindex(
        ids
    )
    return coarse_class(hl.reset_index(drop=True), neuropil.reset_index(drop=True), superclass)


def load_source(tie_rule: str) -> Source:
    """male-cns v1.0 with signs, the frozen input map and interface checked, the rewirable set marked."""
    m = input_map.load(INPUT_MAP, expect_anatomy=ANATOMY_SHA256, expect_calibration=CALIBRATION_SHA256)
    iface_doc = verify_interface(INTERFACE)
    g = load_malecns()
    counts_dir = find_neuropil_counts()
    roi = pq.read_table(counts_dir / "edge_roi_counts.parquet").to_pandas()
    nb = g.neurons
    ids = nb["neuron_id"].to_numpy()
    pre, post = g.edges["pre"].to_numpy(), g.edges["post"].to_numpy()
    count = g.edges["count"].to_numpy()
    if not (
        np.array_equal(roi["pre"].to_numpy(), ids[pre])
        and np.array_equal(roi["post"].to_numpy(), ids[post])
        and np.array_equal(roi["count"].to_numpy(), count)
    ):
        raise ValueError("neuropil counts and connectome weights disagree edge for edge")
    count_ol = roi["count_ol"].to_numpy()
    vpn = np.isin(ids, m.table("vpn_neurons")["neuron_id"].to_numpy())
    dn = np.isin(ids, m.table("dn_pool")["neuron_id"].to_numpy())
    core = (classify_sources(nb) == "core").to_numpy()
    rew = rewirable_mask(core, vpn, pre, post, count, count_ol, tie_rule)

    iface = load_interface(INTERFACE)
    n = len(ids)
    iface_keys = np.sort(
        np.searchsorted(ids, iface["pre"].to_numpy()).astype(np.int64) * n
        + np.searchsorted(ids, iface["post"].to_numpy())
    )
    keys = pre.astype(np.int64) * n + post
    in_iface = vpn[post] | (2 * count_ol > count)
    if not np.array_equal(keys[in_iface], iface_keys):
        raise ValueError("the frozen interface is not the edge set docs/05 2.5 defines on this graph")
    neurons = pd.DataFrame(
        {
            "neuron_id": ids,
            "sign": nb["sign"].to_numpy(),
            "type": nb["type"].to_numpy(),
            "side": nb["side"].to_numpy(),
            "core": core,
            "vpn": vpn,
            "dn": dn,
            "superclass": nb["superclass"].to_numpy(),
        }
    )
    neurons["coarse_class"] = annotation_classes(ids, neurons["superclass"], counts_dir).to_numpy()
    hashes = {
        "connectome": g.content_hash(),
        "neuropil_counts": load_counts_manifest(counts_dir)["hash"],
        "vpn_interface": iface_doc["interface_content_sha256"],
        **m.hashes(),
        "tie_rule": tie_rule,
    }
    return Source(neurons, pre, post, count, rew, hashes)
