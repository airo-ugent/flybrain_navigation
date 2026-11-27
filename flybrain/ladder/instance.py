"""Instances on disk: data/derived/ladder/<rung>/<id>/ with the rewired core edges and a validator report.

``edges.parquet`` holds the rewired core edges (``pre``, ``post`` as male-cns body ids, ``count``,
``weight``: sign x count x in-strength factor); every other edge is the source's, fixed. The id is the
first 16 hex digits of SHA-256 over (source hash, the rung's generator version, rung, seed), so an
instance regenerates into the same directory; a rewrite must reproduce the edge table's content hash
exactly or it is refused. ``manifest.yaml`` carries the source hashes, the generation record (class-table
hash, placeholder notes, swap statistics) and every file's SHA-256;
``validation.yaml`` the validator report. Compressed N9 stores blocks instead: ``pre`` and ``post`` are
group ids, ``count`` the mean count per neuron pair, and ``groups.parquet`` maps every neuron to its groups.
"""

from __future__ import annotations

import datetime as _dt
import os
import shutil
import stat
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import DATA_ROOT, sha256_file
from flybrain.frontend.vpn_interface.build import content_hash

from .rewire import Instance, generator_version
from .source import Source

SCHEMA = "ladder-instance/0.1"
ROOT = DATA_ROOT / "derived" / "ladder"
COLUMNS = ("pre", "post", "count", "weight")


def instance_id(source_sha256: str, rung: str, seed: int) -> str:
    doc = {
        "schema": SCHEMA,
        "source": source_sha256,
        "generator": generator_version(rung),
        "rung": rung,
        "seed": seed,
    }
    return sha256_hex(canonical_json(doc))[:16]


def directory(src: Source, rung: str, seed: int, root: Path = ROOT) -> Path:
    """The directory of (rung, seed) generated from ``src``."""
    return root / rung / instance_id(src.sha256(), rung, seed)


def write(src: Source, inst: Instance, report: dict, root: Path = ROOT) -> Path:
    """Write (or confirm) the instance; returns its directory. A differing rewrite raises."""
    out = directory(src, inst.rung, inst.seed, root)
    ids = src.neurons["neuron_id"].to_numpy()
    grouped = inst.groups is not None
    pre, post = (inst.pre, inst.post) if grouped else (ids[inst.pre], ids[inst.post])
    table = pd.DataFrame({"pre": pre, "post": post, "count": inst.count, "weight": inst.weight})
    h = content_hash(table, COLUMNS)
    if out.exists():
        doc = yaml.safe_load((out / "manifest.yaml").read_text(encoding="utf-8"))
        if doc["edges_content_sha256"] != h:
            raise ValueError(f"{out}: regenerated edges differ from the frozen instance")
        return out
    tmp = out.with_name(f".{out.name}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pandas(table, preserve_index=False), tmp / "edges.parquet", compression="zstd"
    )
    files = ["edges.parquet", "validation.yaml"]
    if grouped:
        groups = pd.DataFrame(
            {"neuron_id": ids, "pre_group": inst.groups[:, 0], "post_group": inst.groups[:, 1]}
        )
        pq.write_table(pa.Table.from_pandas(groups, preserve_index=False), tmp / "groups.parquet")
        files.append("groups.parquet")
    (tmp / "validation.yaml").write_text(yaml.safe_dump(report, sort_keys=False), encoding="utf-8")
    manifest = {
        "schema": SCHEMA,
        "id": out.name,
        "rung": inst.rung,
        "seed": inst.seed,
        "generator": generator_version(inst.rung),
        "source_sha256": src.sha256(),
        "sources": src.hashes,
        "generation": {k: v for k, v in inst.info.items() if k != "retained_by_pass"},
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "built_by": "flybrain/ladder",
        "edges": len(table),
        "edges_content_sha256": h,
        "edges_are": "blocks between groups (groups.parquet)" if grouped else "neurons (body ids)",
        "files": {f: sha256_file(tmp / f) for f in files},
    }
    (tmp / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    for f in tmp.iterdir():
        os.chmod(f, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    tmp.rename(out)
    return out


def read(path: Path) -> tuple[dict, pd.DataFrame]:
    """(manifest, edge table) of a written instance; every file hash and the content hash must match."""
    doc = yaml.safe_load((path / "manifest.yaml").read_text(encoding="utf-8"))
    for f, sha in doc["files"].items():
        if sha256_file(path / f) != sha:
            raise ValueError(f"{path / f}: SHA-256 does not match the manifest")
    table = pq.read_table(path / "edges.parquet").to_pandas()
    if content_hash(table, COLUMNS) != doc["edges_content_sha256"]:
        raise ValueError(f"{path}: edge content hash does not match the manifest")
    return doc, table
