"""Build the committed male-cns v1.0 test fixture (docs/06 section 1, principle 3; under 5 MB).

Selection rule, deterministic: every neuron of the descending types DNa01 and DNa02 (steering DNs)
plus their presynaptic partner neurons ranked by total synapses onto that DN set (ties by body id),
capped at 300; plus the 5 strongest presynaptic bodies that are annotated without a superclass and
the 5 strongest that are not annotated at all, so the fixture exercises the loader's neuron filter.
The fixture holds the three flat tables the loader reads, restricted to these bodies and to the
loader's columns, under the original file names, so ``load_malecns(FIXTURE_DIR)`` runs unchanged.

Rebuild (needs the full download): ``python -I -m flybrain.connectome.fixture`` through
scripts/polite_run.sh; it rewrites the files and data/manifests/fixture.yaml.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from flybrain.connectome import malecns
from flybrain.connectome.sources import MANIFESTS, REPO_ROOT, manifest_hashes, sha256_file

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "malecns_v1.0_subgraph"
FIXTURE_MANIFEST = MANIFESTS / "fixture.yaml"
DN_TYPES = ("DNa01", "DNa02")
MAX_PARTNERS = 300
N_UNCLASSIFIED = 5
N_UNANNOTATED = 5
NT_FIXTURE_COLUMNS = ["body", "cell_type", "consensus_nt", "celltype_predicted_nt"]
MAX_FILE_BYTES = 1_000_000  # the disclosure guard's per-file limit
MAX_TOTAL_BYTES = 5_000_000  # docs/06: fixture under 5 MB
WEIGHTS = malecns.WEIGHTS["all"]


def _top(weights: pd.Series, n: int) -> list[int]:
    df = weights.rename("w").reset_index()
    df.columns = ["body", "w"]
    df = df.sort_values(["w", "body"], ascending=[False, True], kind="stable")
    return df["body"].head(n).astype(np.int64).tolist()


def select_bodies(root: Path) -> dict[str, list[int]]:
    ann = feather.read_table(root / malecns.ANNOTATIONS, columns=["bodyId", "type", "superclass"]).to_pandas()
    dn = ann[ann["type"].isin(DN_TYPES) & ann["superclass"].eq("descending_neuron")]
    dn_ids = sorted(dn["bodyId"].astype(np.int64).tolist())
    if not dn_ids:
        raise ValueError(f"no neurons of types {DN_TYPES}")
    table = feather.read_table(root / WEIGHTS, columns=malecns.WEIGHT_COLUMNS, memory_map=True)
    onto = table.filter(pc.is_in(table["body_post"], value_set=pa.array(dn_ids, type=pa.int64())))
    onto = onto.to_pandas()
    onto = onto[~onto["body_pre"].isin(dn_ids)]
    per_pre = onto.groupby("body_pre")["weight"].sum()
    neuron_ids = set(ann.loc[ann["superclass"].notna(), "bodyId"].astype(np.int64))
    annotated = set(ann["bodyId"].astype(np.int64))
    is_neuron = per_pre.index.isin(list(neuron_ids))
    is_annot = per_pre.index.isin(list(annotated))
    return {
        "dn": dn_ids,
        "partners": sorted(_top(per_pre[is_neuron], MAX_PARTNERS)),
        "unclassified": sorted(_top(per_pre[is_annot & ~is_neuron], N_UNCLASSIFIED)),
        "unannotated": sorted(_top(per_pre[~is_annot], N_UNANNOTATED)),
    }


def _text(values) -> pa.Array:
    return pa.array([None if pd.isna(v) else str(v) for v in values], type=pa.string())


def _write(df: pd.DataFrame, path: Path, text_cols: list[str]) -> None:
    cols = {c: (_text(df[c]) if c in text_cols else pa.array(df[c].to_numpy())) for c in df.columns}
    feather.write_feather(pa.table(cols), path, compression="zstd", compression_level=9)


def build(root: Path, out: Path) -> dict:
    sel = select_bodies(root)
    bodies = np.array(sorted({b for ids in sel.values() for b in ids}), dtype=np.int64)
    value_set = pa.array(bodies, type=pa.int64())

    ann = feather.read_table(root / malecns.ANNOTATIONS, columns=malecns.ANNOTATION_COLUMNS)
    ann = ann.filter(pc.is_in(ann["bodyId"], value_set=value_set)).to_pandas()
    ann = ann.sort_values("bodyId").reset_index(drop=True)
    nt = feather.read_table(root / malecns.NEUROTRANSMITTERS, columns=NT_FIXTURE_COLUMNS)
    nt = nt.filter(pc.is_in(nt["body"], value_set=value_set)).to_pandas()
    nt = nt.sort_values("body").reset_index(drop=True)
    w = feather.read_table(root / WEIGHTS, columns=malecns.WEIGHT_COLUMNS, memory_map=True)
    keep = pc.and_(
        pc.is_in(w["body_pre"], value_set=value_set), pc.is_in(w["body_post"], value_set=value_set)
    )
    w = w.filter(keep).to_pandas().sort_values(["body_pre", "body_post"]).reset_index(drop=True)

    out.mkdir(parents=True, exist_ok=True)
    text_ann = [c for c in malecns.ANNOTATION_COLUMNS if c != "bodyId"]
    _write(ann, out / malecns.ANNOTATIONS, text_ann)
    _write(nt, out / malecns.NEUROTRANSMITTERS, ["cell_type", "consensus_nt", "celltype_predicted_nt"])
    _write(w, out / WEIGHTS, [])
    files = [out / malecns.ANNOTATIONS, out / malecns.NEUROTRANSMITTERS, out / WEIGHTS]
    sizes = {p.name: p.stat().st_size for p in files}
    big = [n for n, s in sizes.items() if s > MAX_FILE_BYTES]
    if big or sum(sizes.values()) > MAX_TOTAL_BYTES:
        raise ValueError(f"fixture too large: {sizes}")
    return {
        "selection": sel,
        "files": files,
        "rows": {"annotations": len(ann), "nt": len(nt), "weights": len(w)},
    }


def write_manifest(result: dict) -> None:
    """Restricted YAML (every value a JSON literal), the data/manifests format of scripts/fetch_data.py."""
    src = manifest_hashes(malecns.DEFAULT_MANIFEST)
    sel = result["selection"]
    j = json.dumps
    rule = (
        f"all {DN_TYPES[0]} and {DN_TYPES[1]} neurons; top {MAX_PARTNERS} presynaptic partner neurons by "
        f"synapses onto them (ties by body id); top {N_UNCLASSIFIED} unclassified and {N_UNANNOTATED} "
        "unannotated presynaptic bodies"
    )
    read = (malecns.ANNOTATIONS, malecns.NEUROTRANSMITTERS, WEIGHTS)
    source_sha = {n: src.get(n) for n in read}
    total = sum(p.stat().st_size for p in result["files"])
    lines = [
        "# Written by flybrain/connectome/fixture.py; re-check with scripts/verify_hashes.py.",
        "# Restricted YAML: every value is a JSON literal. Paths are relative to data/.",
        f"dataset: {j('male-cns-fixture')}",
        f"version: {j('v1.0-dna01-dna02-p300')}",
        f"source: {j('derived from male-cns v1.0 flat-connectome tables by flybrain/connectome/fixture.py')}",
        f"licence: {j('CC-BY-4.0')}",
        f"licence_url: {j('https://creativecommons.org/licenses/by/4.0/')}",
        f"attribution: {j('tests/fixtures/README.md')}",
        f"fetched: {j(_dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat())}",
        f"fetched_by: {j(f'flybrain/connectome/fixture.py on {socket.gethostname()}')}",
        f"local_dir: {j('../tests/fixtures/' + FIXTURE_DIR.name)}",
        f"selection_rule: {j(rule)}",
        f"weights_variant: {j('all')}",
        f"dn_bodies: {j(sel['dn'])}",
        f"partner_count: {j(len(sel['partners']))}",
        f"unclassified_bodies: {j(sel['unclassified'])}",
        f"unannotated_bodies: {j(sel['unannotated'])}",
        f"rows: {j(result['rows'], sort_keys=True)}",
        f"source_sha256: {j(source_sha, sort_keys=True)}",
        f"file_count: {j(len(result['files']))}",
        f"total_bytes: {j(total)}",
        "files:",
    ]
    for p in result["files"]:
        lines += [
            f"  - path: {j('../tests/fixtures/' + FIXTURE_DIR.name + '/' + p.name)}",
            f"    bytes: {j(p.stat().st_size)}",
            f"    sha256: {j(sha256_file(p))}",
        ]
    FIXTURE_MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=malecns.DEFAULT_ROOT)
    args = ap.parse_args(argv)
    result = build(args.root, FIXTURE_DIR)
    for p in result["files"]:
        print(f"{p.stat().st_size:>9,}  {sha256_file(p)}  {p}")
    print(f"rows: {result['rows']}; DN bodies: {result['selection']['dn']}")
    write_manifest(result)
    print(f"wrote {FIXTURE_MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
