"""VPN set, the frozen interface edge set and the first-week VPN-input audit (docs/05 2.5, docs/04 E1 item 2).

Inputs: the male-cns v1.0 annotation table and the per-neuropil counts built by
:mod:`flybrain.connectome.neuropils` from the syn-partners table (edge counts there equal the
connectome-weights table pair for pair). Everything is derived once from the original anatomy (docs/06
principle 5) and written to ``data/derived/vpn_interface/<hash>/``:

- ``vpn_neurons.parquet``: every VPN neuron (body id, type, side) with its type's DN-projecting flag.
- ``vpn_types.parquet``: per VPN type: neurons, output synapses, synapses onto DNs (all edges and edges of
  at least ``min_edge_syn``), DN partners, the DN-projecting flag and the audit flags.
- ``interface_edges.parquet``: every edge onto a VPN and every edge with most synapses in optic-lobe
  neuropils (``2 * count_ol > count``), with the flags, the source classes and the part it belongs to.
  Its content hash (SHA-256 over the canonical column bytes) is the frozen identity of the interface.
- ``audit_by_type.parquet``, ``audit_inputs.parquet``, ``audit_missing_types.parquet``: the audit.
- ``manifest.yaml``: sources, parameters, counts and every file's SHA-256 plus the interface content hash.

The directory hash is SHA-256 over the canonical JSON of the sources (annotation SHA-256 and the
neuropil-counts manifest hash), the parameters and the schema (16 hex digits). An existing directory is
never rewritten with a different interface hash: :func:`write_outputs` refuses, so the table stays frozen.

VPNs are the male-cns ``visual_projection`` (and ``_tbc``) neurons whose type is not a flyvis type (TmY14 is
a male-cns VPN and a flyvis output type; it stays in the front end). A VPN type is DN-projecting when its
neurons make at least ``min_dn_syn`` synapses onto descending neurons over edges of at least
``min_edge_syn`` synapses and these are at least ``min_dn_frac`` of the type's output synapses [design].
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import stat
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.malecns import side_of
from flybrain.connectome.neuropils import ANNOTATIONS, DATASET_ROOT
from flybrain.connectome.neuropils import load_manifest as load_counts_manifest
from flybrain.connectome.sources import DATA_ROOT, sha256_file

from .types import (
    ADDED_UNIT_FAMILIES,
    DN_SUPERCLASSES,
    EXTRA_TARGETS,
    H3_TARGETS,
    UNTYPED_OL,
    VPN_SUPERCLASSES,
    classify_sources,
    is_flyvis_type,
    type_family,
)

SCHEMA_VERSION = "vpn-interface/0.1"
DERIVED_ROOT = DATA_ROOT / "derived" / "vpn_interface"
ANNOTATION_COLUMNS = [
    "bodyId",
    "type",
    "superclass",
    "somaSide",
    "rootSide",
    "assignedOlHex1",
    "assignedOlHex2",
]
EDGE_HASH_COLUMNS = ("pre", "post", "count", "count_ol", "onto_vpn", "ol_majority", "pre_class", "post_class")


@dataclass(frozen=True)
class InterfaceParams:
    """Parameters of the VPN set and the DN-projecting rule ([design] values, open for the PI)."""

    min_edge_syn: int = 5  # docs/01 synapse threshold, used only for the DN-projecting rule
    min_dn_syn: int = 100
    min_dn_frac: float = 0.01
    ol_majority: str = "2 * count_ol > count"  # strict majority of an edge's synapses in optic-lobe ROIs


DEFAULT_PARAMS = InterfaceParams()


# -- inputs -----------------------------------------------------------------------------------------------


def load_neurons() -> pd.DataFrame:
    """The loader's neuron set (bodies with a superclass) with type, superclass, side and hex columns."""
    a = feather.read_table(DATASET_ROOT / ANNOTATIONS, columns=ANNOTATION_COLUMNS).to_pandas()
    a = a[a["superclass"].notna()].sort_values("bodyId", kind="stable").reset_index(drop=True)
    side = side_of(a["somaSide"], a["rootSide"], a["superclass"])
    out = pd.DataFrame(
        {
            "neuron_id": a["bodyId"].astype(np.int64).to_numpy(),
            "type": a["type"].astype(object).where(a["type"].notna(), None).to_numpy(),
            "superclass": a["superclass"].astype(str).to_numpy(),
            "side": side.to_numpy(),
            "has_hex": a["assignedOlHex1"].notna().to_numpy() & a["assignedOlHex2"].notna().to_numpy(),
        }
    )
    out["source_class"] = classify_sources(out).to_numpy()
    return out


# -- VPN set ----------------------------------------------------------------------------------------------


def vpn_tables(
    neurons: pd.DataFrame, edges: pd.DataFrame, params: InterfaceParams = DEFAULT_PARAMS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(VPN neurons, VPN types) with the type-level DN-projecting flag and the audit flags."""
    is_vpn = neurons["superclass"].isin(VPN_SUPERCLASSES).to_numpy() & ~is_flyvis_type(neurons["type"])
    vpn = neurons.loc[is_vpn, ["neuron_id", "type", "superclass", "side", "has_hex"]].copy()
    vpn["type"] = vpn["type"].fillna("<untyped VPN>")
    by_id = neurons.set_index("neuron_id")
    out_e = edges[edges["pre"].isin(vpn["neuron_id"])].copy()
    out_e["pre_type"] = vpn.set_index("neuron_id")["type"].reindex(out_e["pre"]).to_numpy()
    out_e["post_dn"] = by_id["superclass"].reindex(out_e["post"]).isin(DN_SUPERCLASSES).to_numpy()
    total_out = out_e.groupby("pre_type")["count"].sum()
    dn = out_e[out_e["post_dn"]]
    dn_strong = dn[dn["count"] >= params.min_edge_syn]
    types = pd.DataFrame(
        {
            "n_neurons": vpn.groupby("type").size(),
            "n_left": vpn[vpn["side"] == "L"].groupby("type").size(),
            "n_right": vpn[vpn["side"] == "R"].groupby("type").size(),
            "out_syn": total_out,
            "dn_syn": dn.groupby("pre_type")["count"].sum(),
            "dn_syn_strong": dn_strong.groupby("pre_type")["count"].sum(),
            "dn_partners_strong": dn_strong.groupby("pre_type")["post"].nunique(),
        }
    )
    types = types.fillna(0).astype(np.int64)
    types["dn_frac"] = np.where(
        types["out_syn"] > 0, types["dn_syn_strong"] / types["out_syn"].clip(lower=1), 0.0
    )
    types["dn_projecting"] = (types["dn_syn_strong"] >= params.min_dn_syn) & (
        types["dn_frac"] >= params.min_dn_frac
    )
    types["h3_target"] = types.index.isin(H3_TARGETS)
    types["extra_target"] = types.index.isin(EXTRA_TARGETS)
    types["audited"] = types["dn_projecting"] | types["h3_target"] | types["extra_target"]
    types = types.rename_axis("type").reset_index().sort_values("type", kind="stable").reset_index(drop=True)
    missing = [t for t in (*H3_TARGETS, *EXTRA_TARGETS) if t not in set(types["type"])]
    if missing:
        raise ValueError(f"audit targets not among the male-cns VPN types: {missing}")
    vpn = vpn.merge(
        types[["type", "dn_projecting", "audited"]], on="type", how="left", validate="many_to_one"
    )
    return vpn.sort_values("neuron_id").reset_index(drop=True), types


# -- interface edges --------------------------------------------------------------------------------------


def interface_edges(edges: pd.DataFrame, neurons: pd.DataFrame, vpn_ids: np.ndarray) -> pd.DataFrame:
    """Every edge onto a VPN plus every edge with most synapses in optic-lobe neuropils (docs/05 2.5).

    ``part``: "onto_vpn" for edges onto a VPN; otherwise "frontend" when both ends are optic-lobe
    neurons (flyvis or missing types; inside L1) and "core_ol" for the rest (core edges that are fixed
    because most of their synapses lie in optic-lobe neuropils).
    """
    onto = edges["post"].isin(vpn_ids).to_numpy()
    olm = 2 * edges["count_ol"].to_numpy() > edges["count"].to_numpy()
    e = edges.loc[onto | olm, ["pre", "post", "count", "count_ol"]].copy()
    e["onto_vpn"] = onto[onto | olm]
    e["ol_majority"] = olm[onto | olm]
    cls = neurons.set_index("neuron_id")["source_class"]
    is_vpn = pd.Series(True, index=pd.Index(vpn_ids))
    e["pre_class"] = cls.reindex(e["pre"]).to_numpy()
    post_cls = cls.reindex(e["post"]).to_numpy().astype(object)
    post_cls[is_vpn.reindex(e["post"]).fillna(False).to_numpy(bool)] = "vpn"
    e["post_class"] = post_cls
    pre_cls = e["pre_class"].to_numpy().astype(object)
    pre_vpn = is_vpn.reindex(e["pre"]).fillna(False).to_numpy(bool)
    pre_cls[pre_vpn] = "vpn"
    e["pre_class"] = pre_cls
    fe = np.isin(e["pre_class"], ("flyvis", "missing_ol")) & np.isin(
        e["post_class"], ("flyvis", "missing_ol")
    )
    e["part"] = np.where(e["onto_vpn"], "onto_vpn", np.where(fe, "frontend", "core_ol"))
    return e.sort_values(["pre", "post"], kind="stable").reset_index(drop=True)


def content_hash(df: pd.DataFrame, columns: tuple[str, ...]) -> str:
    """SHA-256 over column names, dtypes and values in a fixed byte layout (independent of Parquet)."""
    h = hashlib.sha256()
    h.update(f"{len(df)}\n".encode())
    for c in columns:
        v = df[c].to_numpy()
        if v.dtype == object:
            data = "\0".join("" if x is None else str(x) for x in v).encode("utf-8")
            kind = "str"
        else:
            arr = v.astype(v.dtype.newbyteorder("<")) if v.dtype != bool else v.astype(np.uint8)
            data = np.ascontiguousarray(arr).tobytes()
            kind = str(arr.dtype)
        h.update(f"{c}:{kind}:{len(data)}\n".encode())
        h.update(data)
    return h.hexdigest()


# -- audit ------------------------------------------------------------------------------------------------


def audit(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    neuron_roi: pd.DataFrame,
    vpn: pd.DataFrame,
    types: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the input synapses of every VPN type by source class (docs/04 E1 item 2).

    Returns (by_type, inputs, missing): ``by_type`` one row per VPN type with synapse counts per class
    (flyvis, missing_ol split into LPi, Li and other, core split into VPN and central, unknown = input
    from bodies outside the neuron set), shares and the share of flyvis input from neurons with a male-cns
    column (hex) annotation; ``inputs`` the long table (target type, presynaptic type, class, synapses);
    ``missing`` the optic-lobe types flyvis lacks, ranked by their share of the audited types' input.
    """
    vpn_type = vpn.set_index("neuron_id")["type"]
    by_id = neurons.set_index("neuron_id")
    total_in = neuron_roi.groupby("neuron_id")["post"].sum()
    e = edges[edges["post"].isin(vpn["neuron_id"])].copy()
    e["target"] = vpn_type.reindex(e["post"]).to_numpy()
    e["pre_class"] = by_id["source_class"].reindex(e["pre"]).to_numpy()
    e.loc[e["pre"].isin(vpn["neuron_id"]).to_numpy(), "pre_class"] = "core"  # VPN to VPN: core side
    e["pre_core_vpn"] = e["pre"].isin(vpn["neuron_id"]).to_numpy()
    pre_type = by_id["type"].reindex(e["pre"])
    e["pre_type"] = pre_type.where(pre_type.notna(), None).to_numpy()
    ol_untyped = (e["pre_class"] == "missing_ol") & e["pre_type"].isna()
    e.loc[ol_untyped, "pre_type"] = UNTYPED_OL
    e["pre_type"] = e["pre_type"].fillna("<untyped>")
    e["family"] = [
        type_family(t) if c == "missing_ol" else ""
        for t, c in zip(e["pre_type"], e["pre_class"], strict=True)
    ]
    e["pre_has_hex"] = by_id["has_hex"].reindex(e["pre"]).to_numpy()

    tin = total_in.reindex(vpn["neuron_id"]).fillna(0).groupby(vpn["type"].to_numpy()).sum()
    g = e.groupby("target")
    by = pd.DataFrame({"input_syn": tin})
    by["flyvis"] = e[e["pre_class"] == "flyvis"].groupby("target")["count"].sum()
    miss = e[e["pre_class"] == "missing_ol"]
    by["missing_ol"] = miss.groupby("target")["count"].sum()
    for fam in ADDED_UNIT_FAMILIES:
        by[f"missing_{fam}"] = miss[miss["family"] == fam].groupby("target")["count"].sum()
    by["core"] = e[e["pre_class"] == "core"].groupby("target")["count"].sum()
    by["core_vpn"] = e[e["pre_core_vpn"]].groupby("target")["count"].sum()
    by["neuron_input"] = g["count"].sum()
    by = by.fillna(0).astype(np.int64)
    by["missing_other"] = by["missing_ol"] - by[[f"missing_{f}" for f in ADDED_UNIT_FAMILIES]].sum(axis=1)
    by["core_central"] = by["core"] - by["core_vpn"]
    by["unknown"] = by["input_syn"] - by["neuron_input"]
    if (by["unknown"] < 0).any():
        raise ValueError("neuron-partner input exceeds total input for some VPN type")
    den = by["input_syn"].clip(lower=1)
    for c in ("flyvis", "missing_ol", "core", "unknown"):
        by[f"share_{c}"] = by[c] / den
    added = by[[f"missing_{f}" for f in ADDED_UNIT_FAMILIES]].sum(axis=1)
    by["share_flyvis_plus_added"] = (by["flyvis"] + added) / den
    fe_in = (by["flyvis"] + by["missing_ol"]).clip(lower=1)
    by["frontend_covered_by_flyvis"] = by["flyvis"] / fe_in
    by["frontend_covered_with_added"] = (by["flyvis"] + added) / fe_in
    hexed = e[(e["pre_class"] == "flyvis") & e["pre_has_hex"]].groupby("target")["count"].sum()
    by["flyvis_share_from_hex_neurons"] = (
        hexed.reindex(by.index).fillna(0) / by["flyvis"].clip(lower=1)
    ).to_numpy()
    tmeta = types.set_index("type")
    for c in ("n_neurons", "dn_projecting", "h3_target", "extra_target", "audited", "dn_syn_strong"):
        by[c] = tmeta[c].reindex(by.index).to_numpy()
    by = by.rename_axis("type").reset_index()
    by = by.sort_values(["audited", "share_flyvis"], ascending=[False, False], kind="stable").reset_index(
        drop=True
    )

    inputs = (
        e.groupby(["target", "pre_class", "pre_type", "family"], dropna=False)["count"]
        .sum()
        .reset_index()
        .rename(columns={"count": "syn"})
        .sort_values(["target", "syn"], ascending=[True, False], kind="stable")
        .reset_index(drop=True)
    )
    audited = set(by.loc[by["audited"], "type"])
    total_audited = int(by.loc[by["audited"], "input_syn"].sum())
    total_vpn = int(by["input_syn"].sum())
    m = inputs[inputs["pre_class"] == "missing_ol"]
    ma = m[m["target"].isin(audited)]
    missing = pd.DataFrame(
        {
            "family": m.groupby("pre_type")["family"].first(),
            "syn_audited": ma.groupby("pre_type")["syn"].sum(),
            "n_audited_targets": ma.groupby("pre_type")["target"].nunique(),
            "syn_all_vpn": m.groupby("pre_type")["syn"].sum(),
            "n_vpn_targets": m.groupby("pre_type")["target"].nunique(),
        }
    )
    missing[["syn_audited", "n_audited_targets"]] = missing[["syn_audited", "n_audited_targets"]].fillna(0)
    missing = missing.astype({"syn_audited": np.int64, "n_audited_targets": np.int64})
    missing["share_audited_input"] = missing["syn_audited"] / max(total_audited, 1)
    missing["share_all_vpn_input"] = missing["syn_all_vpn"] / max(total_vpn, 1)
    top = (
        ma.sort_values("syn", ascending=False)
        .groupby("pre_type")["target"]
        .apply(lambda s: ", ".join(s.head(4)))
    )
    missing["top_audited_targets"] = top.reindex(missing.index).fillna("")
    missing = missing.rename_axis("type").reset_index()
    missing = missing.sort_values(["syn_audited", "syn_all_vpn"], ascending=False, kind="stable").reset_index(
        drop=True
    )
    missing.insert(0, "rank", np.arange(1, len(missing) + 1))
    return by, inputs, missing


# -- outputs ----------------------------------------------------------------------------------------------


def directory_hash(sources: dict[str, str], params: InterfaceParams) -> str:
    doc = {"schema": SCHEMA_VERSION, "sources": sources, "params": asdict(params)}
    return sha256_hex(canonical_json(doc))[:16]


def _write_parquet(df: pd.DataFrame, path: Path) -> str:
    tmp = path.with_name(f".{path.name}.part")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    tmp.replace(path)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return sha256_file(path)


@dataclass
class InterfaceBuild:
    out: Path
    manifest: dict
    by_type: pd.DataFrame
    missing: pd.DataFrame


def build(counts_dir: Path, log=print) -> InterfaceBuild:
    """Build every table, write them under ``DERIVED_ROOT/<hash>/`` (frozen) and return what run.py needs."""
    params = DEFAULT_PARAMS
    neurons = load_neurons()
    edges = pq.read_table(Path(counts_dir) / "edge_roi_counts.parquet").to_pandas()
    nroi = pq.read_table(Path(counts_dir) / "neuron_roi_counts.parquet").to_pandas()
    counts_manifest = load_counts_manifest(counts_dir)
    ann_sha = counts_manifest["sources"][ANNOTATIONS]["sha256"]
    sources = {
        ANNOTATIONS: ann_sha,
        "malecns_neuropil_counts": counts_manifest["hash"],
        "malecns_neuropil_counts.edge_roi_counts.parquet": counts_manifest["files"][
            "edge_roi_counts.parquet"
        ]["sha256"],
    }
    log(f"{len(neurons):,} neurons, {len(edges):,} edges from {Path(counts_dir).name}")
    vpn, types = vpn_tables(neurons, edges, params)
    iface = interface_edges(edges, neurons, vpn["neuron_id"].to_numpy())
    iface_hash = content_hash(iface, EDGE_HASH_COLUMNS)
    by_type, inputs, missing = audit(neurons, edges, nroi, vpn, types)
    out = DERIVED_ROOT / directory_hash(sources, params)
    tables = {
        "vpn_neurons.parquet": vpn,
        "vpn_types.parquet": types,
        "interface_edges.parquet": iface,
        "audit_by_type.parquet": by_type,
        "audit_inputs.parquet": inputs,
        "audit_missing_types.parquet": missing,
    }
    manifest = {
        "schema": SCHEMA_VERSION,
        "hash": out.name,
        "interface_content_sha256": iface_hash,
        "interface_hash_columns": list(EDGE_HASH_COLUMNS),
        "dataset": "male-cns",
        "version": "v1.0",
        "licence": "CC-BY-4.0 (derived from the male-cns v1.0 flat connectome)",
        "built_by": "flybrain/frontend/vpn_interface/build.py",
        "sources": sources,
        "params": asdict(params),
        "counts": {
            "neurons": len(neurons),
            "vpn_neurons": len(vpn),
            "vpn_types": len(types),
            "vpn_types_dn_projecting": int(types["dn_projecting"].sum()),
            "vpn_types_audited": int(types["audited"].sum()),
            "interface_edges": len(iface),
            "interface_synapses": int(iface["count"].sum()),
            "interface_edges_by_part": {k: int(v) for k, v in iface["part"].value_counts().items()},
            "interface_synapses_by_part": {
                k: int(v) for k, v in iface.groupby("part")["count"].sum().items()
            },
            "missing_ol_types_onto_audited": int((missing["syn_audited"] > 0).sum()),
        },
    }
    write_outputs(out, tables, manifest)
    log(f"wrote {out} (interface content SHA-256 {iface_hash})")
    return InterfaceBuild(out, manifest, by_type, missing)


def write_outputs(out: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> None:
    """Write tables and manifest.yaml; an existing build must hold the same content.

    Each table's content hash (all columns, :func:`content_hash`) is stored beside its file hash. An
    existing build with the same contents is left as it is (frozen, read-only files). A different
    interface raises (the interface is never rebuilt in place); different audit tables raise too, so a
    change to the audit code cannot leave stale tables behind a matching interface hash.
    """
    out = Path(out)
    mpath = out / "manifest.yaml"
    content = {name: content_hash(df, tuple(df.columns)) for name, df in tables.items()}
    if mpath.is_file():
        old = yaml.safe_load(mpath.read_text(encoding="utf-8"))
        if old.get("interface_content_sha256") != manifest["interface_content_sha256"]:
            raise RuntimeError(
                f"{out}: frozen interface hash {old.get('interface_content_sha256')} differs from the "
                f"rebuild {manifest['interface_content_sha256']}; the interface is never rebuilt in place"
            )
        stale = [n for n, h in content.items() if old.get("files", {}).get(n, {}).get("content_sha256") != h]
        if stale:
            raise RuntimeError(
                f"{out}: tables {stale} differ from the stored build with the same interface; bump "
                "SCHEMA_VERSION (new directory) instead of overwriting"
            )
        verify(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, df in tables.items():
        files[name] = {
            "rows": len(df),
            "sha256": _write_parquet(df, out / name),
            "content_sha256": content[name],
        }
    doc = {**manifest, "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"), "files": files}
    mpath.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    os.chmod(mpath, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def verify(out: Path) -> dict:
    """Check every file hash and the interface content hash against manifest.yaml; return the manifest."""
    out = Path(out)
    doc = yaml.safe_load((out / "manifest.yaml").read_text(encoding="utf-8"))
    for name, meta in doc["files"].items():
        h = sha256_file(out / name)
        if h != meta["sha256"]:
            raise ValueError(f"{out / name}: SHA-256 {h} does not match the manifest {meta['sha256']}")
    iface = pq.read_table(out / "interface_edges.parquet").to_pandas()
    h = content_hash(iface, tuple(doc["interface_hash_columns"]))
    if h != doc["interface_content_sha256"]:
        raise ValueError(
            f"{out}: interface content hash {h} does not match {doc['interface_content_sha256']}"
        )
    return doc


def load_interface(out: Path) -> pd.DataFrame:
    """The frozen interface edge table, verified against its manifest."""
    verify(out)
    return pq.read_table(Path(out) / "interface_edges.parquet").to_pandas()
