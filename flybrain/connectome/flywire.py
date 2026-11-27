"""FlyWire v783 loader from the Zenodo files (docs/05 section 1.4, docs/06 section 2.1).

Neurons are the proofread root ids. Edges sum ``proofread_connections_783`` over neuropils with no
further threshold, which reproduces the Shiu et al. 2024 ``Connectivity_783`` table exactly.

Signs (``signs`` argument; GABA and glutamate inhibitory, everything else excitatory):

- ``"docs05"`` (default), the docs/05 section 1.4 rule: the per-neuron transmitter prediction
  [Eckstein et al. 2024] from the FlyWire neuron annotation table (``nt_type``, or ``top_nt`` in the
  Schlegel et al. 2024 supplement), then the per-type majority where a type is known. The table is not
  in Zenodo 10676866; pass it as ``annotations`` (a DataFrame or a path) or place
  ``ANNOTATIONS_FILE`` next to the Zenodo files. Without a transmitter column the loader falls back to
  a labelled proxy (``connection_proxy``): the output-synapse-weighted mean of the per-connection
  probabilities, arg max. That proxy covers only synapses inside proofread-to-proofread connections
  and gives the opposite sign to Shiu's table for about 4% of presynaptic neurons.
- ``"shiu"``: the ``Excitatory`` column of Shiu's ``Connectivity_783.parquet`` (pinned in
  data/manifests/shiu_model.yaml), for the E1 replication of the Shiu model. Neurons that are never
  presynaptic there keep the docs05 call (they have no outgoing edges, so their sign is moot).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.feather as feather
import pyarrow.parquet as pq

from flybrain.connectome.graph import ConnectomeGraph, build_edges
from flybrain.connectome.signs import (
    CONNECTION_PROXY,
    DEFAULT,
    FLYWIRE_NT,
    KNOWN,
    NEURON_PREDICTION,
    SHIU_TABLE,
    TYPE_MAJORITY,
    nt_to_sign,
    type_majority,
)
from flybrain.connectome.sources import MANIFESTS, RAW_ROOT, MissingTablesError, record_sources

DATASET = "flywire"
VERSION = "v783"
DEFAULT_ROOT = RAW_ROOT / DATASET / VERSION
DEFAULT_MANIFEST = MANIFESTS / f"{DATASET}.yaml"
SHIU_ROOT = RAW_ROOT / "shiu_model" / "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
SHIU_MANIFEST = MANIFESTS / "shiu_model.yaml"
SHIU_CONNECTIVITY = "Connectivity_783.parquet"

CONNECTIONS = "proofread_connections_783.feather"
ROOT_IDS = "proofread_root_ids_783.npy"
ANNOTATIONS = "neuron annotations (nt_type, type, superclass, side): not in Zenodo 10676866"
# Schlegel et al. 2024 supplement (github.com/flyconnectome/flywire_annotations), read if present.
ANNOTATIONS_FILE = "Supplemental_file1_neuron_annotations.tsv"
# Column names of that supplement -> the names used here.
_ANNOTATION_RENAME = {"cell_type": "type", "super_class": "superclass", "top_nt": "nt_type"}
_SIDE = {"left": "L", "right": "R", "center": "M", "centre": "M", "l": "L", "r": "R", "m": "M"}
NT_COLS = [f"{k}_avg" for k in FLYWIRE_NT]


def table_status(root: Path = DEFAULT_ROOT) -> dict[str, bool]:
    return {name: (root / name).is_file() for name in (CONNECTIONS, ROOT_IDS)}


def neuron_transmitters(conn: pd.DataFrame) -> pd.DataFrame:
    """Per presynaptic neuron: synapse-weighted mean NT probabilities, arg max and output synapses."""
    weighted = conn[NT_COLS].to_numpy() * conn["syn_count"].to_numpy()[:, None]
    df = pd.DataFrame(weighted, columns=list(FLYWIRE_NT.values()))
    df["root_id"] = conn["pre_pt_root_id"].to_numpy()
    df["n_out"] = conn["syn_count"].to_numpy()
    agg = df.groupby("root_id", sort=True).sum()
    names = np.array(list(FLYWIRE_NT.values()), dtype=object)
    probs = agg[list(FLYWIRE_NT.values())].to_numpy()
    return pd.DataFrame(
        {"nt": names[probs.argmax(axis=1)], "n_out": agg["n_out"].to_numpy()}, index=agg.index
    )


def _objects(values: pd.Series) -> np.ndarray:
    """Object array with None for every missing value (NaN, NA or empty string)."""
    return np.array([None if pd.isna(v) or v == "" else v for v in values.tolist()], dtype=object)


def read_annotations(path: Path) -> pd.DataFrame:
    """Read a FlyWire neuron annotation table (TSV, or CSV by suffix) as data, never code."""
    sep = "\t" if path.suffix in (".tsv", ".txt") else ","
    return pd.read_csv(path, sep=sep, dtype={"root_id": "int64"}, low_memory=False)


def normalise_annotations(ann: pd.DataFrame) -> pd.DataFrame:
    """Columns root_id and any of type, superclass, side (L/R/M), nt_type (lower case), one row per id.

    Accepts this module's names or those of the Schlegel et al. 2024 supplement (cell_type,
    super_class, top_nt, side as left/right/center).
    """
    df = ann.rename(columns={k: v for k, v in _ANNOTATION_RENAME.items() if v not in ann.columns})
    if "root_id" not in df.columns:
        raise ValueError("annotations need a root_id column")
    keep = ["root_id", *[c for c in ("type", "superclass", "side", "nt_type") if c in df.columns]]
    df = df[keep].copy()
    df["root_id"] = df["root_id"].astype(np.int64)
    if "side" in df.columns:
        side = df["side"].astype("string").str.strip()
        df["side"] = side.str.lower().map(_SIDE).where(side.str.lower().isin(_SIDE), side)
    if "nt_type" in df.columns:
        nt = df["nt_type"].astype("string").str.strip().str.lower()
        nt = nt.replace({"ach": "acetylcholine", "glut": "glutamate", "oct": "octopamine",
                         "ser": "serotonin", "da": "dopamine"})  # fmt: skip
        df["nt_type"] = nt.where(nt.isin(KNOWN))
    for c in ("type", "superclass", "side", "nt_type"):
        if c in df.columns:
            df[c] = _objects(df[c])
    return df.drop_duplicates("root_id")


def shiu_signs(shiu_root: Path = SHIU_ROOT) -> pd.Series:
    """Per presynaptic root id, the sign (+1 or -1) of Shiu's ``Excitatory`` column."""
    t = pq.read_table(shiu_root / SHIU_CONNECTIVITY, columns=["Presynaptic_ID", "Excitatory"]).to_pandas()
    per = t.groupby("Presynaptic_ID", sort=True)["Excitatory"].agg(["min", "max"])
    if (per["min"] != per["max"]).any():
        raise ValueError("Shiu table gives one presynaptic neuron two signs")
    if not per["min"].isin([-1, 1]).all():
        raise ValueError("Shiu Excitatory column outside {+1, -1}")
    return per["min"].astype(np.int64)


def load_flywire(
    root: Path | str = DEFAULT_ROOT,
    annotations: pd.DataFrame | Path | str | None = None,
    manifest: Path | str | None = DEFAULT_MANIFEST,
    verify: bool = False,
    signs: Literal["docs05", "shiu"] = "docs05",
    shiu_root: Path | str = SHIU_ROOT,
    shiu_manifest: Path | str | None = SHIU_MANIFEST,
) -> ConnectomeGraph:
    if signs not in ("docs05", "shiu"):
        raise ValueError(f"signs must be 'docs05' or 'shiu', got {signs!r}")
    root = Path(root)
    status = table_status(root)
    missing = [name for name, ok in status.items() if not ok]
    if missing:
        raise MissingTablesError(DATASET, root, missing)
    read = list(status)
    if annotations is None and (root / ANNOTATIONS_FILE).is_file():
        annotations = root / ANNOTATIONS_FILE
    if isinstance(annotations, (str, Path)):
        ann_path = Path(annotations)
        if ann_path.parent.resolve() == root.resolve():
            read.append(ann_path.name)
        annotations = read_annotations(ann_path)
    ids = np.load(root / ROOT_IDS, allow_pickle=False)
    if ids.size and int(ids.max()) >= 2**63:
        raise OverflowError("root id does not fit int64")
    ids = np.unique(ids.astype(np.int64))
    conn = feather.read_table(
        root / CONNECTIONS, columns=["pre_pt_root_id", "post_pt_root_id", "syn_count", *NT_COLS]
    ).to_pandas()
    known = np.isin(conn["pre_pt_root_id"].to_numpy(), ids) & np.isin(conn["post_pt_root_id"].to_numpy(), ids)
    n_unknown = int((~known).sum())
    conn = conn[known]

    # Per-neuron call: annotation nt_type where given, else the connection-derived proxy.
    nts = neuron_transmitters(conn).reindex(ids)
    nt = nts["nt"].astype(object).where(nts["nt"].notna(), "unclear").to_numpy()
    source = np.where(nts["nt"].notna().to_numpy(), CONNECTION_PROXY, DEFAULT).astype(object)
    n_out = pd.Series(nts["n_out"].fillna(0).to_numpy(), index=ids)
    neurons = pd.DataFrame({"neuron_id": ids, "type": None, "superclass": None, "side": None})
    missing_tables: list[str] = []
    ann = None
    if annotations is not None:
        ann = normalise_annotations(annotations).set_index("root_id").reindex(ids)
        for col in ("type", "superclass", "side"):
            if col in ann.columns:
                neurons[col] = _objects(ann[col])
        if "nt_type" in ann.columns:
            has = ann["nt_type"].notna().to_numpy()
            nt = np.where(has, _objects(ann["nt_type"]), nt)
            source = np.where(has, NEURON_PREDICTION, source)
        else:
            missing_tables.append(ANNOTATIONS + " (no nt_type column)")
    else:
        missing_tables.append(ANNOTATIONS)

    if signs == "docs05" and ann is not None and "type" in ann.columns:
        majority = type_majority(pd.Series(nt, index=ids), ann["type"], n_out).to_numpy()
        typed = ann["type"].notna().to_numpy() & (majority != "unclear")
        nt = np.where(typed, majority, nt)
        source = np.where(typed, TYPE_MAJORITY, source)
    sign = nt_to_sign(pd.Series(nt, dtype=object).astype("string"))
    sources = record_sources(root, read, Path(manifest) if manifest else None, verify)
    if signs == "shiu":
        shiu_root = Path(shiu_root)
        if not (shiu_root / SHIU_CONNECTIVITY).is_file():
            raise MissingTablesError("shiu_model", shiu_root, [SHIU_CONNECTIVITY])
        theirs = shiu_signs(shiu_root).reindex(ids)
        has = theirs.notna().to_numpy()
        sign = np.where(has, theirs.fillna(1).to_numpy(), sign).astype(np.int8)
        source = np.where(has, SHIU_TABLE, source)
        shiu_src = record_sources(
            shiu_root, [SHIU_CONNECTIVITY], Path(shiu_manifest) if shiu_manifest else None, verify
        )
        sources.update({f"shiu_model/{k}": v for k, v in shiu_src.items()})
    neurons["nt"] = nt
    neurons["sign"] = sign
    neurons["sign_source"] = source
    neurons["n_output_synapses"] = n_out.astype(np.int64).to_numpy()

    edges = build_edges(conn["pre_pt_root_id"], conn["post_pt_root_id"], conn["syn_count"], neurons)
    counts = pd.Series(source).value_counts().to_dict()
    notes = [
        f"{len(conn):,} per-neuropil rows summed to {len(edges):,} pairs",
        f"signs {signs}: " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items())),
    ]
    if signs == "shiu":
        notes.append("nt is the per-neuron transmitter call; sign is Shiu's Excitatory column where present")
    if n_unknown:
        notes.append(f"{n_unknown:,} connection rows with an id outside the proofread set dropped")
    return ConnectomeGraph(
        dataset=DATASET,
        version=VERSION,
        neurons=neurons,
        edges=edges,
        sources=sources,
        missing_tables=tuple(missing_tables),
        notes=tuple(notes),
    ).validate()
