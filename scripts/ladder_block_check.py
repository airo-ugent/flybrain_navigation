"""The block-relative change check (PI decision 2 of 2026-10-12) on the existing ladder floor tables; no
instance is regenerated and no floor table is rewritten (docs/decisions/wp3-ladder-block-check.md).

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I \\
        scripts/ladder_block_check.py

For each table (male-cns K = 99, ``ladder_floor/31e074741df015b7``; FlyWire 19 seeds,
``68e559f67aa9b166``) the rewire source is loaded and must hash to the table's source; the block cap of N3c
and N1 (:func:`flybrain.ladder.blockcheck.max_changed_share`) is computed from the source's blocks, and
every row gets the cap and its changed share over the cap beside the absolute share. Writes
data/derived/ladder_block_check/<id>/ (report.parquet, manifest.yaml); the id hashes the inputs (floor
table file hashes, source hashes, rule), and an existing directory is never overwritten. A smoke under
the decisions of 2026-10-12, not the registration.
"""

from __future__ import annotations

import datetime as _dt
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import DATA_ROOT, sha256_file
from flybrain.ladder.blockcheck import max_changed_share, relative_table
from flybrain.ladder.flywire import load_flywire_source
from flybrain.ladder.source import load_source
from flybrain.provenance.run_card import git_state

FLOOR_ROOT = DATA_ROOT / "derived" / "ladder_floor"
OUT_ROOT = DATA_ROOT / "derived" / "ladder_block_check"
TABLES = {"male-cns": ("31e074741df015b7", load_source), "flywire": ("68e559f67aa9b166", load_flywire_source)}
RUNGS = ("N3c", "N1")
STATUS = "smoke: PI decision 2 of 2026-10-12, not yet the OSF registration"
RULE = (
    "per block, full neurons (edges = pairs they could hold) keep every edge, peeled until none is left; "
    "every other neuron keeps at least 2 x edges - pairs; per block the larger of the row and column "
    "sums; cap = 1 - kept / rewirable edges, an upper bound on the share any instance can change"
)


def main() -> int:
    inputs, tables, caps_out = {}, [], {}
    for name, (floor_id, load) in TABLES.items():
        d = FLOOR_ROOT / floor_id
        doc = yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8"))
        if sha256_file(d / "floor.parquet") != doc["files"]["floor.parquet"]:
            raise ValueError(f"{d}: floor.parquet does not match its manifest")
        src = load(doc["sources"]["ties_fixed"]["tie_rule"])
        if src.sha256() != doc["sources"]["ties_fixed"]["source_sha256"]:
            raise ValueError(f"{name}: source {src.sha256()[:16]} is not the floor table's")
        caps = {r: max_changed_share(src, r) for r in RUNGS}
        print(f"{name}: {caps}", flush=True)
        t = relative_table(pq.read_table(d / "floor.parquet").to_pandas(), caps)
        t.insert(0, "dataset", name)
        t.insert(1, "floor_table", floor_id)
        tables.append(t)
        caps_out[name] = caps
        inputs[name] = {
            "floor_table": floor_id,
            "floor_parquet_sha256": doc["files"]["floor.parquet"],
            "floor_manifest_sha256": sha256_file(d / "manifest.yaml"),
            "source_sha256": src.sha256(),
        }
    key = {"schema": "ladder-block-check/0.1", "inputs": inputs, "rungs": list(RUNGS), "rule": RULE}
    out = OUT_ROOT / sha256_hex(canonical_json(key))[:16]
    if out.exists():
        print(f"{out} exists; not overwritten")
        return 0
    report = pd.concat(tables, ignore_index=True)
    summary = []
    for (ds, rung), g in report[report["rung"] != "identity"].groupby(["dataset", "rung"], sort=False):
        s = {"dataset": ds, "rung": rung, "instances": len(g), "check": g["check"].iloc[0]}
        for col in ("edges_changed", "max_changed_share", "relative"):
            if g[col].notna().any():
                s[col] = [float(g[col].median()), float(g[col].min()), float(g[col].max())]
        if g["passed"].notna().any():
            s["passed"] = int(g["passed"].astype(bool).sum())
        summary.append(s)
    out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(report, preserve_index=False), out / "report.parquet")
    manifest = {
        **key,
        "status": STATUS,
        "caps": caps_out,
        "summary": summary,
        "summary_columns": "median, min, max over the table's instances",
        "git": dict(zip(("sha", "dirty"), git_state(), strict=True)),
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "files": {"report.parquet": sha256_file(out / "report.parquet")},
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump(summary, sort_keys=False))
    print(f"report {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
