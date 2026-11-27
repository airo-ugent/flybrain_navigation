"""FlyWire v783 mapping table for the N7 replication (docs/05 section 1.4; docs/04 E1 item 6 and E4).

Reads the pinned FlyWire annotation table (Schlegel et al. 2024 supplement 1, commit a83b2776; its
optic-lobe types are those of Matsliah et al. 2024, both optic lobes), the Zenodo v783 connection and
per-neuron neuropil tables, and the male-cns v1.0 annotation table (type, superclass, ``flywireType``).
Neurons are the proofread root ids, as in :func:`flybrain.connectome.flywire.load_flywire`.

- Superclasses are written in the male-cns vocabulary (``SUPERCLASS``; FlyWire ``sensory`` neurons of
  cell class ``visual`` become ``ol_sensory``), so the male-cns interface code applies unchanged; the
  FlyWire name stays in ``flywire_superclass``.
- flyvis types on FlyWire: identical names plus ``FLYWIRE_TO_FLYVIS_RENAMED``, each rename being the
  ``flywireType`` male-cns gives the corresponding male-cns type (:func:`flyvis_table` lists both).
- An edge's synapses lie where the connection table puts them: each row of
  ``proofread_connections_783`` is one (pre, post, neuropil) triple with its synapse count, so ``count``
  sums an edge's rows and ``count_ol`` its rows in optic-lobe neuropils (``OPTIC_LOBE``). The per-neuron
  neuropil tables (all partners, fragments included) give each neuron's synapses per neuropil: its total
  input (audit) and its primary neuropil (N3c fallback).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.feather as feather

from flybrain.connectome.flywire import (
    ANNOTATIONS_FILE,
    CONNECTIONS,
    DEFAULT_ROOT,
    ROOT_IDS,
    read_annotations,
)
from flybrain.connectome.malecns import DEFAULT_ROOT as MALECNS_ROOT
from flybrain.connectome.neuropils import ANNOTATIONS as MALECNS_ANNOTATIONS
from flybrain.connectome.sources import MANIFESTS, manifest_hashes
from flybrain.frontend.vpn_interface.types import (
    DN_SUPERCLASSES,
    FLYVIS_CELL_TYPES,
    OPTIC_LOBE_SUPERCLASSES,
    VPN_SUPERCLASSES,
    is_flyvis_type,
    malecns_flyvis_map,
    type_family,
)

NEUROPIL_PRE = "per_neuron_neuropil_count_pre_783.feather"
NEUROPIL_POST = "per_neuron_neuropil_count_post_783.feather"
OPTIC_LOBE = ("LA", "ME", "AME", "LO", "LOP")  # FlyWire neuropils <base>_L, <base>_R
UNASSIGNED = "UNASGD"

SUPERCLASS = {
    "optic": "ol_intrinsic",
    "visual_projection": "visual_projection",
    "visual_centrifugal": "visual_centrifugal",
    "central": "cb_intrinsic",
    "descending": "descending_neuron",
    "ascending": "ascending_neuron",
    "sensory": "cb_sensory",
    "sensory_ascending": "sensory_ascending",
    "motor": "cb_motor",
    "endocrine": "cb_endocrine",
}
VISUAL_SENSORY = "ol_sensory"  # FlyWire sensory, cell class visual (photoreceptors)

FLYWIRE_TO_FLYVIS_RENAMED: dict[str, tuple[str, ...]] = {
    "R1-6": ("R1", "R2", "R3", "R4", "R5", "R6"),
    "CT1": ("CT1(Lo1)", "CT1(M10)"),
    "TmY9q": ("TmY9",),
    "TmY9q__perp": ("TmY9",),
    "Tm5f": ("Tm5Y",),
    "Tm31": ("Tm30",),
    "TmY11": ("TmY13",),
    "Tm27": ("TmY18",),
}
# FlyWire "Am" (2 lamina neurons) and "TmY18" (1 neuron) map by name; FlyWire "Am1" (lobula plate),
# which male-cns Am1 names as its flywireType, does not.

_SIDE = {"left": "L", "right": "R", "center": "M"}


def flyvis_map(types) -> dict[str, tuple[str, ...]]:
    """FlyWire type -> flyvis type(s) for every name in ``types`` that maps (identical or renamed)."""
    fv = set(FLYVIS_CELL_TYPES)
    return {
        t: FLYWIRE_TO_FLYVIS_RENAMED.get(t, (t,)) for t in types if t in FLYWIRE_TO_FLYVIS_RENAMED or t in fv
    }


def is_flyvis(types: pd.Series) -> np.ndarray:
    """True where the FlyWire type name is a flyvis type (identical or renamed)."""
    return types.isin(set(FLYVIS_CELL_TYPES) | set(FLYWIRE_TO_FLYVIS_RENAMED)).to_numpy()


def is_optic_lobe(neuropil: pd.Series) -> np.ndarray:
    """True where the FlyWire neuropil (side suffix dropped) is in ``OPTIC_LOBE``."""
    return neuropil.astype(str).str.replace(r"_[LR]$", "", regex=True).isin(OPTIC_LOBE).to_numpy()


def load_neurons(root=DEFAULT_ROOT) -> pd.DataFrame:
    """Every proofread neuron (sorted id) with type, superclass (male-cns vocabulary), flywire_superclass,
    cell_class, side (L, R, M or missing), hemilineage (``ito_lee_hemilineage``), has_hex (False: no column
    fields read) and source_class (flyvis, missing_ol, core)."""
    ids = np.unique(np.load(root / ROOT_IDS, allow_pickle=False).astype(np.int64))
    a = read_annotations(root / ANNOTATIONS_FILE).drop_duplicates("root_id").set_index("root_id").reindex(ids)

    def col(name):
        s = a[name].astype(object)
        return s.where(s.notna() & (s != ""), None).to_numpy()

    fw_super, cell_class = col("super_class"), col("cell_class")
    sup = pd.Series(fw_super, dtype=object).map(SUPERCLASS)
    sup[(pd.Series(fw_super) == "sensory") & (pd.Series(cell_class) == "visual")] = VISUAL_SENSORY
    side = pd.Series(col("side"), dtype=object).map(_SIDE)
    out = pd.DataFrame(
        {
            "neuron_id": ids,
            "type": col("cell_type"),
            "superclass": sup.to_numpy(),
            "flywire_superclass": fw_super,
            "cell_class": cell_class,
            "side": side.to_numpy(),
            "hemilineage": col("ito_lee_hemilineage"),
            "has_hex": False,
        }
    )
    # flyvis (a FlyWire name of a flyvis type), missing_ol (other optic-lobe superclass) or core
    ol = out["superclass"].isin(OPTIC_LOBE_SUPERCLASSES).to_numpy()
    out["source_class"] = np.where(is_flyvis(out["type"]), "flyvis", np.where(ol, "missing_ol", "core"))
    return out


def connection_rows(ids: np.ndarray, root=DEFAULT_ROOT) -> pd.DataFrame:
    """Rows (pre, post, neuropil, syn_count) of the connection table with both ends in ``ids``."""
    t = feather.read_table(
        root / CONNECTIONS, columns=["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"]
    )
    t = t.to_pandas().rename(columns={"pre_pt_root_id": "pre", "post_pt_root_id": "post"})
    return t[np.isin(t["pre"].to_numpy(), ids) & np.isin(t["post"].to_numpy(), ids)].reset_index(drop=True)


def edge_counts(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (pre, post) neuron-id pair: count (all synapses) and count_ol (in optic-lobe neuropils)."""
    r = rows.assign(count_ol=np.where(is_optic_lobe(rows["neuropil"]), rows["syn_count"], 0))
    e = r.groupby(["pre", "post"], sort=True)[["syn_count", "count_ol"]].sum().reset_index()
    return e.rename(columns={"syn_count": "count"}).astype({"count": np.int64, "count_ol": np.int64})


def neuropil_totals(rows: pd.DataFrame) -> pd.DataFrame:
    """Synapses per neuropil in the proofread-to-proofread connections, with the optic-lobe flag."""
    t = rows.groupby("neuropil")["syn_count"].sum().rename("synapses").reset_index()
    t["optic_lobe"] = is_optic_lobe(t["neuropil"])
    return t.sort_values("synapses", ascending=False, kind="stable").reset_index(drop=True)


def neuron_neuropil_counts(ids: np.ndarray, root=DEFAULT_ROOT) -> pd.DataFrame:
    """Long table neuron_id, neuropil, pre, post from the per-neuron neuropil tables (neurons in ``ids``)."""
    parts = []
    for name, side, col in (
        (NEUROPIL_PRE, "pre_pt_root_id", "pre"),
        (NEUROPIL_POST, "post_pt_root_id", "post"),
    ):
        t = feather.read_table(root / name).to_pandas().rename(columns={side: "neuron_id", "count": col})
        parts.append(t[np.isin(t["neuron_id"].to_numpy(), ids)].set_index(["neuron_id", "neuropil"]))
    out = parts[0].join(parts[1], how="outer").fillna(0).astype(np.int64)
    return out.reset_index().sort_values(["neuron_id", "neuropil"], kind="stable").reset_index(drop=True)


def primary_neuropil(nroi: pd.DataFrame) -> pd.Series:
    """Per neuron_id the neuropil with most synapses (pre + post), side suffix dropped, UNASGD skipped."""
    r = nroi[nroi["neuropil"] != UNASSIGNED]
    r = r.assign(n=r["pre"] + r["post"], neuropil=r["neuropil"].str.replace(r"_[LR]$", "", regex=True))
    r = r.groupby(["neuron_id", "neuropil"], as_index=False)["n"].sum()
    r = r.sort_values(["neuron_id", "n", "neuropil"], ascending=[True, False, True], kind="stable")
    return r.drop_duplicates("neuron_id").set_index("neuron_id")["neuropil"]


# -- the male-cns side and the comparison tables -----------------------------------------------------------


def malecns_neurons() -> pd.DataFrame:
    """male-cns v1.0 neurons (bodies with a superclass): neuron_id, type, superclass, flywire_type."""
    a = feather.read_table(
        MALECNS_ROOT / MALECNS_ANNOTATIONS, columns=["bodyId", "type", "superclass", "flywireType"]
    ).to_pandas()
    a = a[a["superclass"].notna()].sort_values("bodyId", kind="stable")
    return pd.DataFrame(
        {
            "neuron_id": a["bodyId"].to_numpy(np.int64),
            "type": a["type"].astype(object).where(a["type"].notna(), None).to_numpy(),
            "superclass": a["superclass"].astype(str).to_numpy(),
            "flywire_type": a["flywireType"].astype(object).where(a["flywireType"].notna(), None).to_numpy(),
        }
    )


def _per_type(n: pd.DataFrame, flyvis: np.ndarray) -> pd.DataFrame:
    t = n.assign(
        vpn=n["superclass"].isin(VPN_SUPERCLASSES).to_numpy() & ~flyvis,
        dn=n["superclass"].isin(DN_SUPERCLASSES),
    )[n["type"].notna()]
    g = t.groupby("type")
    return pd.DataFrame(
        {
            "n": g.size(),
            "superclass": g["superclass"].agg(lambda s: s.mode().iloc[0]),
            "vpn": g["vpn"].any(),
            "dn": g["dn"].any(),
        }
    )


def type_table(fw: pd.DataFrame, mc: pd.DataFrame) -> pd.DataFrame:
    """One row per type name in either dataset: neurons and superclass per side, VPN and DN flags, whether
    the names agree, and the male-cns types whose ``flywireType`` is this FlyWire name."""
    f = _per_type(fw, is_flyvis(fw["type"])).add_prefix("flywire_")
    m = _per_type(mc, is_flyvis_type(mc["type"])).add_prefix("malecns_")
    t = f.join(m, how="outer")
    for c in ("flywire_n", "malecns_n"):
        t[c] = t[c].fillna(0).astype(np.int64)
    for c in ("flywire_vpn", "flywire_dn", "malecns_vpn", "malecns_dn"):
        t[c] = t[c].astype("boolean").fillna(False).astype(bool)
    t["match"] = np.where(
        (t["flywire_n"] > 0) & (t["malecns_n"] > 0),
        "both",
        np.where(t["flywire_n"] > 0, "flywire_only", "malecns_only"),
    )
    via = mc[mc["flywire_type"].notna() & mc["type"].notna()].groupby("flywire_type")["type"]
    t["malecns_types_by_flywireType"] = (
        via.agg(lambda s: ";".join(sorted(set(s)))).reindex(t.index).fillna("")
    )
    t["family"] = [type_family(x) for x in t.index]
    for c in ("flywire_superclass", "malecns_superclass"):  # missing as None (hashed as "")
        t[c] = t[c].astype(object).where(t[c].notna(), None)
    return t.rename_axis("type").reset_index().sort_values("type", kind="stable").reset_index(drop=True)


def family_table(types: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Per family of the ``flag`` set (``vpn`` or ``dn``): types and neurons per dataset, types in both."""
    rows = []
    for fam, d in types[types[f"flywire_{flag}"] | types[f"malecns_{flag}"]].groupby("family"):
        fw, mc = d[d[f"flywire_{flag}"]], d[d[f"malecns_{flag}"]]
        rows.append(
            {
                "family": fam,
                "flywire_types": len(fw),
                "flywire_neurons": int(fw["flywire_n"].sum()),
                "malecns_types": len(mc),
                "malecns_neurons": int(mc["malecns_n"].sum()),
                "types_in_both": int((d[f"flywire_{flag}"] & d[f"malecns_{flag}"]).sum()),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("malecns_neurons", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def superclass_table(fw: pd.DataFrame, mc: pd.DataFrame) -> pd.DataFrame:
    """FlyWire superclass (and cell class where it decides) -> male-cns superclass, neurons on each side."""
    keys = [fw["flywire_superclass"].fillna("<none>"), fw["superclass"].fillna("<none>")]
    t = fw.groupby(keys).size().rename("flywire_neurons").reset_index()
    t["malecns_neurons"] = t["superclass"].map(mc["superclass"].value_counts()).fillna(0).astype(np.int64)
    return t.sort_values("flywire_neurons", ascending=False, kind="stable").reset_index(drop=True)


def flyvis_table(fw: pd.DataFrame, mc: pd.DataFrame) -> pd.DataFrame:
    """Per flyvis type: its FlyWire and male-cns names with neuron counts (empty where absent) and the
    ``flywireType`` values of those male-cns neurons (the basis of ``FLYWIRE_TO_FLYVIS_RENAMED``)."""
    fwc, mcc = fw["type"].value_counts(), mc["type"].value_counts()
    fmap, mmap = flyvis_map(fwc.index), malecns_flyvis_map(mcc.index)
    rows = []
    for ft in FLYVIS_CELL_TYPES:
        a = sorted(t for t, v in fmap.items() if ft in v)
        b = sorted(t for t, v in mmap.items() if ft in v)
        rows.append(
            {
                "flyvis_type": ft,
                "flywire_types": ";".join(a),
                "flywire_neurons": int(fwc.reindex(a).sum()),
                "malecns_types": ";".join(b),
                "malecns_neurons": int(mcc.reindex(b).sum()),
                "malecns_flywireTypes": ";".join(
                    sorted(set(mc.loc[mc["type"].isin(b), "flywire_type"].dropna()))
                ),
            }
        )
    return pd.DataFrame(rows)


def source_hashes() -> dict[str, str]:
    """SHA-256 of every input file, from data/manifests."""
    fw = manifest_hashes(MANIFESTS / "flywire.yaml")
    ann = manifest_hashes(MANIFESTS / "flywire_annotations.yaml")
    mc = manifest_hashes(MANIFESTS / "male-cns.yaml")
    out = {k: fw[k] for k in (CONNECTIONS, ROOT_IDS, NEUROPIL_PRE, NEUROPIL_POST)}
    out[ANNOTATIONS_FILE] = ann[ANNOTATIONS_FILE]
    out[MALECNS_ANNOTATIONS] = mc[MALECNS_ANNOTATIONS]
    return out
