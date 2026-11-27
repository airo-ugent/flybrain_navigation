"""The loaded-graph schema shared by every connectome loader, its CSR builder, hash and summary.

A :class:`ConnectomeGraph` holds a neuron table (one row per neuron, row order = neuron index,
sorted by ``neuron_id``) and an edge table (one row per ordered pair, sorted by ``pre, post``) with
the raw synapse count beside the signed weight ``sign_pre * count`` (docs/05 section 4.1: weights are
g * sign * count; the global gain g is the engine's business and is not applied here).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from flybrain.connectome.signs import SIGN_SOURCES

SCHEMA_VERSION = "connectome-graph/0.1"

# Required neuron columns and dtypes; loaders may add more columns after these.
NEURON_COLUMNS: dict[str, str] = {
    "neuron_id": "int64",
    "type": "text",  # str or missing
    "superclass": "text",  # str or missing
    "side": "text",  # "L", "R", "M" or missing
    "nt": "text",  # transmitter used for the sign, or "unclear"
    "sign": "int8",  # +1 or -1
    "sign_source": "text",  # one of signs.SIGN_SOURCES
}
TEXT_DTYPES = frozenset({"object", "str", "string"})  # "text": any pandas string-holding dtype
EDGE_COLUMNS: dict[str, str] = {
    "pre": "int32",  # neuron index (row of the neuron table)
    "post": "int32",
    "count": "int32",  # raw synapse count, > 0
    "weight": "int32",  # sign of pre * count
}


@dataclass(frozen=True)
class ConnectomeGraph:
    dataset: str
    version: str
    neurons: pd.DataFrame
    edges: pd.DataFrame
    sources: dict[str, str | None] = field(default_factory=dict)  # file name -> SHA-256
    missing_tables: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def n_neurons(self) -> int:
        return len(self.neurons)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def index_of(self, neuron_ids) -> np.ndarray:
        """Neuron indices for body or root ids; raises KeyError on an unknown id."""
        ids = self.neurons["neuron_id"].to_numpy()
        q = np.asarray(neuron_ids, dtype=np.int64)
        pos = np.searchsorted(ids, q)
        ok = (pos < len(ids)) & (ids[np.minimum(pos, len(ids) - 1)] == q)
        if not ok.all():
            raise KeyError(f"unknown neuron ids: {q[~ok][:10].tolist()}")
        return pos.astype(np.int64)

    def validate(self) -> ConnectomeGraph:
        """Check the schema and invariants; returns self so loaders can chain it."""
        for table, cols in (("neurons", NEURON_COLUMNS), ("edges", EDGE_COLUMNS)):
            df = getattr(self, table)
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(f"{table}: missing columns {missing}")
            for c, dt in cols.items():
                ok = str(df[c].dtype) in TEXT_DTYPES if dt == "text" else str(df[c].dtype) == dt
                if not ok:
                    raise ValueError(f"{table}.{c}: dtype {df[c].dtype}, expected {dt}")
            if not isinstance(df.index, pd.RangeIndex) or df.index.start != 0 or df.index.step != 1:
                raise ValueError(f"{table}: index must be a RangeIndex from 0")
        n = self.neurons
        ids = n["neuron_id"].to_numpy()
        if len(ids) > 1 and not (np.diff(ids) > 0).all():
            raise ValueError("neurons: neuron_id must be unique and sorted ascending")
        if not n["sign"].isin([-1, 1]).all():
            raise ValueError("neurons: sign must be +1 or -1")
        if not n["sign_source"].isin(SIGN_SOURCES).all():
            raise ValueError("neurons: unknown sign_source")
        e = self.edges
        pre, post = e["pre"].to_numpy(), e["post"].to_numpy()
        if len(e):
            if pre.min() < 0 or post.min() < 0 or max(pre.max(), post.max()) >= len(n):
                raise ValueError("edges: neuron index out of range")
            if (e["count"].to_numpy() <= 0).any():
                raise ValueError("edges: count must be positive")
            key = pre.astype(np.int64) * len(n) + post
            if not (np.diff(key) > 0).all():
                raise ValueError("edges: (pre, post) must be unique and sorted")
            expect = n["sign"].to_numpy()[pre].astype(np.int64) * e["count"].to_numpy()
            if not np.array_equal(expect, e["weight"].to_numpy()):
                raise ValueError("edges: weight != sign[pre] * count")
        return self

    def to_csr(
        self,
        values: Literal["weight", "count"] = "weight",
        orientation: Literal["pre_post", "post_pre"] = "pre_post",
        dtype=np.float32,
    ) -> sp.csr_matrix:
        """Sparse N x N matrix of signed weights (default) or raw counts.

        ``pre_post`` (default) puts the presynaptic neuron on the rows: the convention of every engine
        in flybrain.core (``Engine.from_graph``) and of Shiu's ``Presynaptic_Index x
        Postsynaptic_Index``. ``post_pre`` is its transpose, so ``W @ spikes`` is each neuron's input.
        """
        n = self.n_neurons
        rows, cols = self.edges["post"].to_numpy(), self.edges["pre"].to_numpy()
        if orientation == "pre_post":
            rows, cols = cols, rows
        elif orientation != "post_pre":
            raise ValueError(f"unknown orientation {orientation!r}")
        data = self.edges[values].to_numpy().astype(dtype)
        m = sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=dtype)
        m.sort_indices()
        return m

    def content_hash(self) -> str:
        """SHA-256 over dataset, version, the required neuron columns and the edge table."""
        h = hashlib.sha256()
        h.update(json.dumps([SCHEMA_VERSION, self.dataset, self.version]).encode())
        n = self.neurons
        h.update(n["neuron_id"].to_numpy().astype("<i8").tobytes())
        h.update(n["sign"].to_numpy().astype("i1").tobytes())
        for c in ("type", "superclass", "side", "nt", "sign_source"):
            vals = [None if pd.isna(v) else str(v) for v in n[c].tolist()]
            h.update(json.dumps(vals, separators=(",", ":")).encode())
        for c in EDGE_COLUMNS:
            h.update(self.edges[c].to_numpy().astype("<i4").tobytes())
        return h.hexdigest()

    def summary(self) -> dict:
        n, e = self.neurons, self.edges
        sign_pre = n["sign"].to_numpy()[e["pre"].to_numpy()] if len(e) else np.array([], dtype=np.int8)
        counts = e["count"].to_numpy().astype(np.int64)
        superclass = n["superclass"].fillna("<none>")
        return {
            "dataset": self.dataset,
            "version": self.version,
            "neurons": len(n),
            "edges": len(e),
            "synapses": int(counts.sum()),
            "excitatory_edges": int((sign_pre > 0).sum()),
            "inhibitory_edges": int((sign_pre < 0).sum()),
            "inhibitory_synapses": int(counts[sign_pre < 0].sum()),
            "autapses": int((e["pre"] == e["post"]).sum()),
            "inhibitory_neurons": int((n["sign"] < 0).sum()),
            "sign_source": {k: int(v) for k, v in n["sign_source"].value_counts().sort_index().items()},
            "nt": {k: int(v) for k, v in n["nt"].value_counts().sort_index().items()},
            "superclass": {k: int(v) for k, v in superclass.value_counts().sort_index().items()},
            "missing_tables": list(self.missing_tables),
            "content_hash": self.content_hash(),
        }


def format_summary(summary: dict) -> str:
    lines = [f"{summary['dataset']} {summary['version']}"]
    for k in ("neurons", "edges", "synapses", "excitatory_edges", "inhibitory_edges",
              "inhibitory_synapses", "autapses", "inhibitory_neurons"):  # fmt: skip
        lines.append(f"  {k:<20} {summary[k]:>14,}")
    for k in ("sign_source", "nt", "superclass"):
        lines.append(f"  {k}:")
        lines.extend(f"    {name:<26} {v:>10,}" for name, v in summary[k].items())
    lines.append(f"  missing_tables       {summary['missing_tables'] or 'none'}")
    lines.append(f"  content_hash         {summary['content_hash']}")
    return "\n".join(lines)


def build_edges(pre_ids, post_ids, counts, neurons: pd.DataFrame) -> pd.DataFrame:
    """Edge table from id arrays: maps ids to indices, sums duplicate pairs, sorts, signs.

    Pairs with either end outside ``neurons`` must already be dropped.
    """
    ids = neurons["neuron_id"].to_numpy()
    pre = np.searchsorted(ids, np.asarray(pre_ids, dtype=np.int64))
    post = np.searchsorted(ids, np.asarray(post_ids, dtype=np.int64))
    cnt = np.asarray(counts, dtype=np.int64)
    key = pre.astype(np.int64) * len(ids) + post
    order = np.argsort(key, kind="stable")
    key, cnt = key[order], cnt[order]
    uniq, start = np.unique(key, return_index=True)
    summed = np.add.reduceat(cnt, start) if len(cnt) else cnt
    if summed.size and summed.max() >= 2**31:
        raise OverflowError("synapse count does not fit int32")
    pre_u, post_u = (uniq // len(ids)).astype(np.int32), (uniq % len(ids)).astype(np.int32)
    weight = neurons["sign"].to_numpy()[pre_u].astype(np.int32) * summed.astype(np.int32)
    return pd.DataFrame({"pre": pre_u, "post": post_u, "count": summed.astype(np.int32), "weight": weight})
