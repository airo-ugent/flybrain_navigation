"""male-cns v1.0 loader from the flat-connectome Feather files (docs/05 section 1.4, docs/06 section 2.1).

Neurons are the bodies with a ``superclass`` annotation; this gives the 166,700 neurons of the
release notes (docs/01). Edges come from a ``connectome-weights`` table (variant ``all`` by default,
``significant-only`` or ``traced-only`` on request; the substrate variant is a WP1 decision) restricted
to pairs with both ends in the neuron set. Signs follow :func:`flybrain.connectome.signs.malecns_signs`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from flybrain.connectome.graph import NEURON_COLUMNS, ConnectomeGraph, build_edges
from flybrain.connectome.signs import malecns_signs
from flybrain.connectome.sources import MANIFESTS, RAW_ROOT, MissingTablesError, record_sources

DATASET = "male-cns"
VERSION = "v1.0"
DEFAULT_ROOT = RAW_ROOT / DATASET / VERSION
DEFAULT_MANIFEST = MANIFESTS / f"{DATASET}.yaml"

ANNOTATIONS = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NEUROTRANSMITTERS = "body-neurotransmitters-male-cns-v1.0.feather"
WEIGHTS = {
    "all": "connectome-weights-male-cns-v1.0-minconf-0.5.feather",
    "significant-only": "connectome-weights-male-cns-v1.0-minconf-0.5-significant-only.feather",
    "traced-only": "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
}
ANNOTATION_COLUMNS = ["bodyId", "type", "instance", "superclass", "class", "somaSide", "rootSide", "status"]
NT_COLUMNS = ["body", "consensus_nt", "celltype_predicted_nt"]
WEIGHT_COLUMNS = ["body_pre", "body_post", "weight"]


def table_status(root: Path = DEFAULT_ROOT, variant: str = "all") -> dict[str, bool]:
    """Which of the tables this loader reads are present under ``root``."""
    names = (ANNOTATIONS, NEUROTRANSMITTERS, WEIGHTS[variant])
    return {name: (root / name).is_file() for name in names}


def _str_or_none(s: pd.Series) -> pd.Series:
    s = s.astype(object)
    return s.where(s.notna() & (s != ""), None)


def side_of(soma_side: pd.Series, root_side: pd.Series, superclass: pd.Series) -> pd.Series:
    """``somaSide``; for descending neurons ``rootSide`` where it is L or R (docs/05 section 1.4)."""
    soma = _str_or_none(soma_side)
    root = _str_or_none(root_side)
    use_root = superclass.eq("descending_neuron").to_numpy() & root.isin(["L", "R"]).to_numpy()
    return soma.where(~use_root, root)


def load_neurons(root: Path, nt_present: bool) -> pd.DataFrame:
    ann = feather.read_table(root / ANNOTATIONS, columns=ANNOTATION_COLUMNS).to_pandas()
    ann = ann[ann["superclass"].notna()]
    ann = ann.sort_values("bodyId", kind="stable").reset_index(drop=True)
    if ann["bodyId"].duplicated().any():
        raise ValueError(f"{ANNOTATIONS}: duplicate bodyId")
    if nt_present:
        nt = feather.read_table(root / NEUROTRANSMITTERS, columns=NT_COLUMNS).to_pandas()
        if nt["body"].duplicated().any():
            raise ValueError(f"{NEUROTRANSMITTERS}: duplicate body")
        ann = ann.merge(nt, how="left", left_on="bodyId", right_on="body", validate="one_to_one")
    else:
        ann["consensus_nt"] = pd.NA
        ann["celltype_predicted_nt"] = pd.NA
    signs = malecns_signs(ann["consensus_nt"], ann["celltype_predicted_nt"])
    neurons = pd.DataFrame(
        {
            "neuron_id": ann["bodyId"].astype(np.int64).to_numpy(),
            "type": _str_or_none(ann["type"]).to_numpy(),
            "superclass": _str_or_none(ann["superclass"]).to_numpy(),
            "side": side_of(ann["somaSide"], ann["rootSide"], ann["superclass"]).to_numpy(),
            "nt": signs["nt"].to_numpy(),
            "sign": signs["sign"].to_numpy(),
            "sign_source": signs["sign_source"].to_numpy(),
            "class": _str_or_none(ann["class"]).to_numpy(),
            "instance": _str_or_none(ann["instance"]).to_numpy(),
            "status": _str_or_none(ann["status"]).to_numpy(),
            "consensus_nt": _str_or_none(ann["consensus_nt"]).to_numpy(),
            "celltype_predicted_nt": _str_or_none(ann["celltype_predicted_nt"]).to_numpy(),
        }
    )
    return neurons[[*NEURON_COLUMNS, *[c for c in neurons.columns if c not in NEURON_COLUMNS]]]


def load_weights(path: Path, neuron_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Read a connectome-weights table and keep pairs with both ends in ``neuron_ids``."""
    table = feather.read_table(path, columns=WEIGHT_COLUMNS, memory_map=True)
    value_set = pa.array(neuron_ids, type=pa.int64())
    keep = pc.and_(
        pc.is_in(table["body_pre"], value_set=value_set), pc.is_in(table["body_post"], value_set=value_set)
    )
    total_rows = table.num_rows
    total_syn = int(pc.sum(table["weight"]).as_py() or 0)
    table = table.filter(keep)
    pre = table["body_pre"].to_numpy()
    post = table["body_post"].to_numpy()
    w = table["weight"].to_numpy()
    if (w <= 0).any():
        raise ValueError(f"{path.name}: non-positive synapse count")
    stats = {
        "rows": total_rows,
        "synapses": total_syn,
        "rows_kept": len(w),
        "synapses_kept": int(w.sum()),
    }
    return pre, post, w, stats


def load_malecns(
    root: Path | str = DEFAULT_ROOT,
    variant: str = "all",
    manifest: Path | str | None = DEFAULT_MANIFEST,
    verify: bool = False,
) -> ConnectomeGraph:
    """Load male-cns v1.0 as a validated :class:`ConnectomeGraph`.

    The annotation and weights tables are required (``MissingTablesError`` lists what is absent);
    without the neurotransmitter table every sign defaults to excitatory and the table is reported in
    ``missing_tables``. ``verify`` hashes every file read against ``manifest``.
    """
    root = Path(root)
    if variant not in WEIGHTS:
        raise ValueError(f"unknown weights variant {variant!r}; choose from {sorted(WEIGHTS)}")
    status = table_status(root, variant)
    missing = tuple(name for name, ok in status.items() if not ok)
    hard = [m for m in missing if m != NEUROTRANSMITTERS]
    if hard:
        raise MissingTablesError(DATASET, root, missing)
    nt_present = NEUROTRANSMITTERS not in missing
    neurons = load_neurons(root, nt_present)
    pre, post, w, stats = load_weights(root / WEIGHTS[variant], neurons["neuron_id"].to_numpy())
    edges = build_edges(pre, post, w, neurons)
    notes = [
        f"weights variant {variant}: {stats['rows_kept']:,} of {stats['rows']:,} rows and "
        f"{stats['synapses_kept']:,} of {stats['synapses']:,} synapses have both ends in the neuron set",
        "neuron set: bodies with a superclass annotation",
    ]
    if len(edges) != stats["rows_kept"]:
        notes.append(f"{stats['rows_kept'] - len(edges):,} duplicate (pre, post) rows summed")
    if not nt_present:
        notes.append("neurotransmitter table missing: every sign defaults to +1")
    read = [name for name, ok in status.items() if ok]
    return ConnectomeGraph(
        dataset=DATASET,
        version=VERSION,
        neurons=neurons,
        edges=edges,
        sources=record_sources(root, read, Path(manifest) if manifest else None, verify),
        missing_tables=missing,
        notes=tuple(notes),
    ).validate()
