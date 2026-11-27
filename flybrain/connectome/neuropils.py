"""Per-neuropil synapse counts per neuron and per edge from the male-cns syn-partners tables.

docs/05 sections 1.4 and 2.5 need, per neuron, where its synapses lie (class N3c falls back on "the
neuropil with most synapses"; the interface holds "every edge with most synapses in optic-lobe
neuropils"). The flat connectome gives this only per synapse: each row of
``syn-partners-male-cns-v1.0-minconf-0.5[-variant].feather`` is one pre-to-post connection with the
postsynaptic body and its ROI (``primary_post``). This module streams those 124 M to 312 M rows in
record batches and writes, under ``data/derived/malecns_neuropil_counts/<hash>/``:

- ``neuron_roi_counts.parquet``: ``neuron_id, roi, pre, post`` (one row per neuron and ROI with a nonzero
  count). ``pre`` counts the neuron's outgoing connections whose postsynaptic site lies in ``roi``,
  ``post`` its incoming connections there; partners of any kind count (fragments included), so the
  totals match the body's full connection counts at this confidence, not only the neuron-to-neuron graph.
- ``edge_roi_counts.parquet``: ``pre, post, count, count_ol`` for every ordered pair of neurons (both ends
  in the loader's neuron set), with ``count`` the connections and ``count_ol`` those in optic-lobe ROIs.
- ``roi_totals.parquet``: connections per ROI over the whole table.
- ``manifest.yaml``: source files with their SHA-256 (hashed at build time), parameters, row counts,
  the output files' SHA-256 and the directory hash.

The ROI of a connection is the ROI of its postsynaptic site, as neuPrint assigns connection ROIs;
``<unspecified>`` is kept as its own ROI. The directory hash is SHA-256 over the canonical JSON of the
source hashes, the parameters and the schema version (first 16 hex digits), so a rebuild from the same
inputs lands in the same directory and a changed input in a new one.

Run (detached; about 10 minutes for the "all" variant)::

    scripts/polite_run.sh -c 16 -m 64G -t neuropil_counts -- \\
        uv run --frozen python -I -m flybrain.connectome.neuropils --variant all
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import DATA_ROOT, RAW_ROOT, manifest_hashes, sha256_file

SCHEMA_VERSION = "malecns-neuropil-counts/0.1"
DATASET_ROOT = RAW_ROOT / "male-cns" / "v1.0"
MANIFEST = DATA_ROOT / "manifests" / "male-cns.yaml"
DERIVED_ROOT = DATA_ROOT / "derived" / "malecns_neuropil_counts"
ANNOTATIONS = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
SYN_PARTNERS = {
    "all": "syn-partners-male-cns-v1.0-minconf-0.5.feather",
    "significant-only": "syn-partners-male-cns-v1.0-minconf-0.5-significant-only.feather",
    "traced-only": "syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather",
}
SYN_COLUMNS = ("body_pre", "body_post", "primary_post")

# Optic-lobe neuropils of male-cns v1.0 (ROI names as in ``primary_post``, side in parentheses):
# lamina, medulla, accessory medulla, lobula, lobula plate and the unassigned optic-lobe volume.
OPTIC_LOBE_BASES: tuple[str, ...] = ("LA", "ME", "AME", "LO", "LOP", "Optic-unspecified")
UNSPECIFIED_ROI = "<unspecified>"


def roi_base_side(roi: str) -> tuple[str, str | None]:
    """Split a male-cns ROI name into base and side.

    ``"LOP(R)"`` -> ``("LOP", "R")``, ``"EB"`` -> ``("EB", None)``.

    Only a trailing ``(L)`` or ``(R)`` is a side; ``"HTct(UTct-T3)(L)"`` -> ``("HTct(UTct-T3)", "L")``.
    """
    if roi.endswith("(L)") or roi.endswith("(R)"):
        return roi[:-3], roi[-2]
    return roi, None


def is_optic_lobe(roi: str) -> bool:
    return roi_base_side(roi)[0] in OPTIC_LOBE_BASES


def neuron_ids_from_annotations(root: Path = DATASET_ROOT) -> np.ndarray:
    """Sorted body ids with a superclass annotation: the loader's neuron set (flybrain.connectome.malecns)."""
    t = feather.read_table(root / ANNOTATIONS, columns=["bodyId", "superclass"]).to_pandas()
    ids = np.sort(t.loc[t["superclass"].notna(), "bodyId"].to_numpy(dtype=np.int64))
    if len(ids) and (np.diff(ids) == 0).any():
        raise ValueError(f"{ANNOTATIONS}: duplicate bodyId")
    return ids


def _lookup(ids: np.ndarray, bodies: np.ndarray) -> np.ndarray:
    """Index of each body in sorted ``ids``, -1 where it is not there."""
    pos = np.searchsorted(ids, bodies)
    pos_c = np.minimum(pos, len(ids) - 1)
    return np.where(ids[pos_c] == bodies, pos_c, -1).astype(np.int64)


def _reduce(keys: np.ndarray, *values: np.ndarray) -> tuple[np.ndarray, ...]:
    """Sum ``values`` over equal ``keys``; returns sorted unique keys and the sums."""
    order = np.argsort(keys, kind="stable")
    k = keys[order]
    start = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if len(k) else np.zeros(0, dtype=np.int64)
    return (k[start], *(np.add.reduceat(v[order], start) if len(k) else v[:0] for v in values))


@dataclass
class NeuropilCounts:
    """Aggregated counts (see the module docstring)."""

    rois: list[str]
    neuron_ids: np.ndarray
    pre: np.ndarray  # (n_neurons, n_rois) int64
    post: np.ndarray  # (n_neurons, n_rois) int64
    edges: pd.DataFrame  # pre, post (neuron ids), count, count_ol
    roi_totals: np.ndarray  # (n_rois,) int64
    stats: dict[str, int]

    def neuron_table(self) -> pd.DataFrame:
        n, r = np.nonzero((self.pre > 0) | (self.post > 0))
        return pd.DataFrame(
            {
                "neuron_id": self.neuron_ids[n],
                "roi": pd.Categorical.from_codes(r, categories=self.rois),
                "pre": self.pre[n, r].astype(np.int64),
                "post": self.post[n, r].astype(np.int64),
            }
        )

    def roi_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "roi": self.rois,
                "optic_lobe": [is_optic_lobe(r) for r in self.rois],
                "connections": self.roi_totals.astype(np.int64),
            }
        )


def aggregate_syn_partners(
    path: Path,
    neuron_ids: np.ndarray,
    batches_per_chunk: int = 64,
    consolidate_every: int = 8,
    progress: Callable[[int, int, float], None] | None = None,
) -> NeuropilCounts:
    """Stream a syn-partners Feather file and aggregate per (neuron, ROI) and per neuron pair.

    Only ``body_pre``, ``body_post`` and ``primary_post`` are read (``IpcReadOptions.included_fields``);
    ``neuron_ids`` must be sorted and unique. Memory stays at the dense (neuron x ROI) count arrays plus
    the running pair table.
    """
    neuron_ids = np.asarray(neuron_ids, dtype=np.int64)
    if len(neuron_ids) == 0 or (np.diff(neuron_ids) <= 0).any():
        raise ValueError("neuron_ids must be non-empty, sorted and unique")
    n = len(neuron_ids)
    shift = np.int64(max(1, int(n - 1).bit_length()))
    source = pa.memory_map(str(path))
    schema = ipc.open_file(source).schema
    fields = [schema.get_field_index(c) for c in SYN_COLUMNS]
    if min(fields) < 0:
        raise ValueError(f"{path.name}: missing columns {SYN_COLUMNS}")
    reader = ipc.open_file(source, options=ipc.IpcReadOptions(included_fields=fields))

    rois: list[str] = []
    roi_index: dict[str, int] = {}
    pre_counts: dict[int, np.ndarray] = {}  # roi -> per-neuron counts, grown as ROIs appear
    post_counts: dict[int, np.ndarray] = {}
    roi_totals: dict[int, int] = {}
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    stats = dict(rows=0, rows_pre_neuron=0, rows_post_neuron=0, rows_neuron_pair=0, rows_null_roi=0)
    t0 = time.monotonic()
    nb = reader.num_record_batches

    def consolidate() -> None:
        if len(parts) > 1:
            k = np.concatenate([p[0] for p in parts])
            c = np.concatenate([p[1] for p in parts])
            o = np.concatenate([p[2] for p in parts])
            parts[:] = [_reduce(k, c, o)]

    for b0 in range(0, nb, batches_per_chunk):
        batches = [reader.get_batch(i) for i in range(b0, min(nb, b0 + batches_per_chunk))]
        tab = pa.Table.from_batches(batches)
        pre_b = tab.column("body_pre").to_numpy()
        post_b = tab.column("body_post").to_numpy()
        roi_col = tab.column("primary_post")
        codes = np.empty(len(pre_b), dtype=np.int64)
        off = 0
        for chunk in roi_col.chunks:
            # dictionaries may differ between batches: map each through its own dictionary to global ids
            if not pa.types.is_dictionary(chunk.type):
                chunk = chunk.dictionary_encode()
            names = chunk.dictionary.to_pylist()
            remap = np.empty(len(names) + 1, dtype=np.int64)
            for j, name in enumerate(names):
                if name not in roi_index:
                    roi_index[name] = len(rois)
                    rois.append(name)
                remap[j] = roi_index[name]
            idx = chunk.indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64)
            if UNSPECIFIED_ROI not in roi_index:
                roi_index[UNSPECIFIED_ROI] = len(rois)
                rois.append(UNSPECIFIED_ROI)
            remap[-1] = roi_index[UNSPECIFIED_ROI]  # null ROI -> <unspecified>
            stats["rows_null_roi"] += int((idx < 0).sum())
            codes[off : off + len(idx)] = remap[idx]
            off += len(idx)
        pi = _lookup(neuron_ids, pre_b)
        qi = _lookup(neuron_ids, post_b)
        stats["rows"] += len(pre_b)
        n_roi = len(rois)
        for r, cnt in enumerate(np.bincount(codes, minlength=n_roi)):
            if cnt:
                roi_totals[r] = roi_totals.get(r, 0) + int(cnt)
        for which, idx_arr, store in (("pre", pi, pre_counts), ("post", qi, post_counts)):
            m = idx_arr >= 0
            stats[f"rows_{which}_neuron"] += int(m.sum())
            key = codes[m] * n + idx_arr[m]
            flat = np.bincount(key, minlength=n_roi * n).reshape(n_roi, n)
            for r in np.flatnonzero(flat.any(axis=1)):
                if r not in store:
                    store[r] = np.zeros(n, dtype=np.int64)
                store[r] += flat[r]
        both = (pi >= 0) & (qi >= 0)
        stats["rows_neuron_pair"] += int(both.sum())
        keys = (pi[both] << shift) | qi[both]
        ol_lut = np.array([is_optic_lobe(r) for r in rois], dtype=bool)
        ol = ol_lut[codes[both]]
        parts.append(_reduce(keys, np.ones(len(keys), dtype=np.int64), ol.astype(np.int64)))
        if len(parts) >= consolidate_every:
            consolidate()
        if progress is not None:
            progress(min(nb, b0 + batches_per_chunk), nb, time.monotonic() - t0)

    consolidate()
    keys, cnt, cnt_ol = parts[0] if parts else (np.zeros(0, np.int64),) * 3
    mask = np.int64((1 << int(shift)) - 1)
    edges = pd.DataFrame(
        {
            "pre": neuron_ids[keys >> shift],
            "post": neuron_ids[keys & mask],
            "count": cnt.astype(np.int64),
            "count_ol": cnt_ol.astype(np.int64),
        }
    )
    n_roi = len(rois)
    pre = np.zeros((n, n_roi), dtype=np.int64)
    post = np.zeros((n, n_roi), dtype=np.int64)
    for r, v in pre_counts.items():
        pre[:, r] = v
    for r, v in post_counts.items():
        post[:, r] = v
    totals = np.array([roi_totals.get(r, 0) for r in range(n_roi)], dtype=np.int64)
    # canonical ROI order: sorted names, so the output does not depend on batch order
    order = np.argsort(np.array(rois, dtype=object), kind="stable")
    rois_sorted = [rois[i] for i in order]
    stats["edges"] = len(edges)
    return NeuropilCounts(rois_sorted, neuron_ids, pre[:, order], post[:, order], edges, totals[order], stats)


def _params(variant: str) -> dict:
    return {
        "variant": variant,
        "roi_of_connection": "primary_post (ROI of the postsynaptic site)",
        "optic_lobe_bases": list(OPTIC_LOBE_BASES),
        "neuron_set": "bodies with a superclass annotation (flybrain.connectome.malecns)",
        "partners_in_neuron_counts": "any body (fragments included)",
        "edges": "ordered pairs with both ends in the neuron set; no synapse threshold",
    }


def output_hash(sources: dict[str, str], variant: str) -> str:
    """Directory hash: SHA-256 over the canonical JSON of sources, parameters and schema (16 hex digits)."""
    return sha256_hex(
        canonical_json({"schema": SCHEMA_VERSION, "sources": sources, "params": _params(variant)})
    )[:16]


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.part")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    tmp.replace(path)


def _rel(path: Path) -> str:
    path = Path(path)
    return str(path.relative_to(DATA_ROOT)) if path.is_relative_to(DATA_ROOT) else str(path)


def build_neuropil_counts(
    root: Path = DATASET_ROOT,
    variant: str = "all",
    out_root: Path = DERIVED_ROOT,
    manifest: Path | None = MANIFEST,
    log: Callable[[str], None] = print,
) -> Path:
    """Aggregate, write the outputs and manifest.yaml, and return the output directory."""
    if variant not in SYN_PARTNERS:
        raise ValueError(f"unknown variant {variant!r}; choose from {sorted(SYN_PARTNERS)}")
    names = [ANNOTATIONS, SYN_PARTNERS[variant]]
    pinned = manifest_hashes(manifest)
    sources: dict[str, str] = {}
    for name in names:
        log(f"hashing {name}")
        h = sha256_file(root / name)
        if name in pinned and pinned[name] != h:
            raise ValueError(f"{name}: SHA-256 {h} does not match the manifest {pinned[name]}")
        sources[name] = h
    digest = output_hash(sources, variant)
    out = Path(out_root) / digest
    out.mkdir(parents=True, exist_ok=True)
    ids = neuron_ids_from_annotations(root)
    log(f"{len(ids):,} neurons; streaming {SYN_PARTNERS[variant]}")

    def progress(done: int, total: int, elapsed: float) -> None:
        if done == total or done % (8 * 64) == 0:
            log(f"  batches {done}/{total}, {elapsed:.0f} s")

    counts = aggregate_syn_partners(root / SYN_PARTNERS[variant], ids, progress=progress)
    tables = {
        "neuron_roi_counts.parquet": counts.neuron_table(),
        "edge_roi_counts.parquet": counts.edges,
        "roi_totals.parquet": counts.roi_table(),
    }
    files = {}
    for name, df in tables.items():
        _write_parquet(df, out / name)
        files[name] = {"rows": len(df), "sha256": sha256_file(out / name)}
    doc = {
        "schema": SCHEMA_VERSION,
        "hash": digest,
        "dataset": "male-cns",
        "version": "v1.0",
        "licence": "CC-BY-4.0 (derived from the male-cns v1.0 flat connectome)",
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "built_by": "flybrain/connectome/neuropils.py",
        "sources": {name: {"path": _rel(root / name), "sha256": h} for name, h in sources.items()},
        "params": _params(variant),
        "stats": {k: int(v) for k, v in counts.stats.items()},
        "n_neurons": len(ids),
        "n_rois": len(counts.rois),
        "files": files,
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    log(f"wrote {out}")
    return out


def find_neuropil_counts() -> Path:
    """The "all" variant's output directory built from the manifest-pinned sources; raises if absent."""
    pinned = manifest_hashes(MANIFEST)
    names = [ANNOTATIONS, SYN_PARTNERS["all"]]
    missing = [n for n in names if n not in pinned]
    if missing:
        raise FileNotFoundError(f"no manifest hash for {missing}")
    out = DERIVED_ROOT / output_hash({n: pinned[n] for n in names}, "all")
    if not (out / "manifest.yaml").is_file():
        raise FileNotFoundError(
            f"{out}: neuropil counts not built; run python -I -m flybrain.connectome.neuropils --variant all"
        )
    return out


def load_manifest(out: Path) -> dict:
    return yaml.safe_load((Path(out) / "manifest.yaml").read_text(encoding="utf-8"))


def verify_outputs(out: Path) -> None:
    """Re-hash the output files against manifest.yaml; raise on a mismatch."""
    doc = load_manifest(out)
    for name, meta in doc["files"].items():
        h = sha256_file(Path(out) / name)
        if h != meta["sha256"]:
            raise ValueError(f"{out / name}: SHA-256 {h} does not match manifest {meta['sha256']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default="all", choices=sorted(SYN_PARTNERS))
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(f"[{_dt.datetime.now():%H:%M:%S}] {msg}", flush=True)

    build_neuropil_counts(variant=args.variant, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
