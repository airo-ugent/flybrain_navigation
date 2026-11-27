"""The ladder report under PI decision 14 of 2026-10-12 (docs/decisions/wp3-ladder-report-decided.md): N3c
stays the type-level rung, its validity is the 30% floor, and the absolute changed share, the block cap and
the chance level are reported together; the 90% edges-changed rule is no gate for type-level rungs (N1
keeps it). No instance is regenerated and no floor table is rewritten.

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I \\
        scripts/ladder_report_decided.py

For each table (male-cns K = 99, ``ladder_floor/31e074741df015b7``; FlyWire 19 seeds,
``68e559f67aa9b166``) the floor table must match its manifest and the rewire source must hash to the
table's source; the cap and the chance level of N3c and N1 come from the source's blocks
(:func:`flybrain.ladder.blockcheck.max_changed_share`). Writes one directory per table,
data/derived/ladder_report/<id>/ (report.parquet, manifest.yaml, run_card.yaml; the id hashes the inputs
and the rule; an existing directory is never overwritten), and the figure light and dark to
data/figures/WP3_ladder_report/<id>/. A smoke under the decisions of 2026-10-12, not the registration.
"""

from __future__ import annotations

import datetime as _dt
import os
import sys
import textwrap

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from matplotlib.figure import Figure

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import DATA_ROOT, sha256_file
from flybrain.ladder.blockcheck import decided_table, max_changed_share
from flybrain.ladder.floor import FLOOR
from flybrain.ladder.flywire import load_flywire_source
from flybrain.ladder.source import load_source
from flybrain.provenance.run_card import git_state, hardware, plain_run_card
from flybrain.viz.figures import new_figure, save_themed
from flybrain.viz.style import MARKERS, Theme, theme_context

FLOOR_ROOT = DATA_ROOT / "derived" / "ladder_floor"
OUT_ROOT = DATA_ROOT / "derived" / "ladder_report"
EXPERIMENT_DIR = "WP3_ladder_report"
TABLES = {
    "male-cns": ("31e074741df015b7", "K = 99 per rung", load_source),
    "flywire": ("68e559f67aa9b166", "19 seeds", load_flywire_source),
}
RUNGS = ("N3c", "N1")
STATUS = "smoke: PI decision 14 of 2026-10-12, not yet the OSF registration"
RULE = (
    "validity of every rung: the 30% floor on the changed share of effective VPN-to-DN weight; the "
    "edges-changed check is a gate for N1 (absolute >= 0.95) and reported, not a gate, for the type-level "
    "rungs (N3c: relative >= 0.90 beside the absolute share); reported together: the absolute share, the "
    "block cap (1 - kept / rewirable edges, an upper bound) and the chance level (sum over edges of "
    "min(1, d_pre d_post / block edges), a configuration-model approximation)"
)


def summarise(t: pd.DataFrame) -> list[dict]:
    """Per rung: median, min and max of the shares, the floor and the check with its role."""
    out = []
    for rung, g in t[t["rung"] != "identity"].groupby("rung", sort=False):
        s: dict = {"rung": rung, "instances": len(g)}
        for col in ("changed_share", "edges_changed", "kept_share", "relative"):
            if g[col].notna().any():
                s[col] = [float(g[col].median()), float(g[col].min()), float(g[col].max())]
        for col in ("max_changed_share", "chance_kept_share", "chance_changed_share"):
            if g[col].notna().any():
                s[col] = float(g[col].iloc[0])
        s["floor"] = f"clears on {int(g['floor_passed'].astype(bool).sum())} of {len(g)} (>= {FLOOR})"
        role = g["check_role"].iloc[0]
        if pd.isna(role):
            s["edges_changed_check"] = "none"
        else:
            passed = int(g["passed"].astype(bool).sum())
            s["edges_changed_check"] = f"{g['check'].iloc[0]}, {role}: passes {passed} of {len(g)}"
        out.append(s)
    return out


def shares_figure(t: pd.DataFrame, title: str, *, theme: Theme = "light") -> Figure:
    """Per rung: each instance's share of edges changed (points), the block cap (solid bar) and the chance
    level (dashed bar, the share a random block-preserving graph changes)."""
    rungs = [r for r in ("N5", "N1", "N3c") if r in set(t["rung"])]
    with theme_context(theme) as p:
        fig = new_figure(theme, 6.4, 4.4)
        ax = fig.subplots()
        for i, rung in enumerate(rungs):
            g = t[t["rung"] == rung]
            jitter = np.linspace(-0.12, 0.12, len(g))
            label = "edges changed, per instance" if i == 0 else None
            ax.scatter(
                i + jitter,
                g["edges_changed"],
                s=14,
                marker=MARKERS[0],
                color=p.series[0],
                zorder=3,
                label=label,
            )
            cap, chance = g["max_changed_share"].iloc[0], g["chance_changed_share"].iloc[0]
            if pd.notna(cap):
                ax.hlines(cap, i - 0.3, i + 0.3, color=p.series[1], lw=2, zorder=4, label="block cap")
                ax.hlines(
                    chance,
                    i - 0.3,
                    i + 0.3,
                    color=p.series[2],
                    lw=2,
                    ls=(0, (4, 2)),
                    zorder=4,
                    label="chance level (random block-preserving graph)",
                )
                marks = [(cap, f"cap {cap:.3f}"), (chance, f"chance {chance:.3f}")]
                if abs(cap - chance) < 0.03:  # one label where the two bars meet
                    marks = [(cap, f"cap {cap:.3f}, chance {chance:.3f}")]
                for y, text in marks:
                    ax.annotate(text, (i + 0.32, y), va="center", fontsize=7.5, color=p.ink_secondary)
            role = g["check_role"].iloc[0]
            role = "no edges-changed check" if pd.isna(role) else f"check: {role}"
            floor = f"floor clears {int(g['floor_passed'].astype(bool).sum())} of {len(g)}"
            ax.annotate(
                f"median {g['edges_changed'].median():.3f}\n{floor}\n{role}",
                (i, 0.02),
                xycoords=("data", "axes fraction"),
                ha="center",
                va="bottom",
                fontsize=7,
                color=p.ink_secondary,
            )
        ax.set_xticks(range(len(rungs)), rungs)
        ax.set_xlim(-0.5, len(rungs) + 0.15)
        ax.set_ylim(0.4, 1.05)
        ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:.0%}")
        ax.set_ylabel("share of rewirable edges changed")
        ax.grid(axis="x", visible=False)
        handles, labels = ax.get_legend_handles_labels()
        seen = dict(zip(labels, handles, strict=True))  # one entry per measure
        ax.legend(seen.values(), seen.keys(), loc="center left", bbox_to_anchor=(0.0, 0.55), fontsize=7.5)
        ax.set_title(textwrap.fill(title, 78), fontsize=9)
    return fig


def report(name: str, floor_id: str, count: str, load) -> None:
    d = FLOOR_ROOT / floor_id
    doc = yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8"))
    if sha256_file(d / "floor.parquet") != doc["files"]["floor.parquet"]:
        raise ValueError(f"{d}: floor.parquet does not match its manifest")
    src = load(doc["sources"]["ties_fixed"]["tie_rule"])
    if src.sha256() != doc["sources"]["ties_fixed"]["source_sha256"]:
        raise ValueError(f"{name}: source {src.sha256()[:16]} is not the floor table's")
    inputs = {
        "floor_table": floor_id,
        "floor_parquet_sha256": doc["files"]["floor.parquet"],
        "floor_manifest_sha256": sha256_file(d / "manifest.yaml"),
        "source_sha256": src.sha256(),
    }
    key = {
        "schema": "ladder-report-decided/0.1",
        "dataset": name,
        "inputs": inputs,
        "rungs": list(RUNGS),
        "rule": RULE,
    }
    rid = sha256_hex(canonical_json(key))[:16]
    out = OUT_ROOT / rid
    if out.exists():
        print(f"{out} exists; not overwritten", flush=True)
        return
    caps = {r: max_changed_share(src, r) for r in RUNGS}
    print(f"{name}: {caps}", flush=True)
    t = decided_table(pq.read_table(d / "floor.parquet").to_pandas(), caps)
    t.insert(0, "dataset", name)
    t.insert(1, "floor_table", floor_id)
    summary = summarise(t)
    out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pandas(t, preserve_index=False), out / "report.parquet")
    title = (
        f"{name}, {count}: edges changed, block cap and chance level per rung. "
        "N3c's 90% check is reported, not a gate (PI decision 14); smoke, not yet the registration"
    )
    paths = save_themed(shares_figure, t, title, experiment=EXPERIMENT_DIR, run=rid, name="change_shares")
    card = plain_run_card(
        {
            "run_id": f"wp3-ladder-report-{rid}",
            "paper": "A",
            "experiment": "E2",
            "work_package": "WP3",
            "step": "ladder report under PI decision 14 (no regeneration)",
            **key,
            "status": STATUS,
        },
        engine="none (graph only)",
        task="WP3 ladder report under PI decision 14 (graph only)",
    )
    cpus, threads = len(os.sched_getaffinity(0)), os.environ.get("OMP_NUM_THREADS")
    card.provenance.hardware = hardware(f"{cpus} CPUs visible, OMP_NUM_THREADS {threads}")
    card.write(out / "run_card.yaml")
    manifest = {
        **key,
        "status": STATUS,
        "caps": caps,
        "summary": summary,
        "summary_columns": "median, min, max over the table's instances; cap and chance per rung",
        "figures": [f"figures/{EXPERIMENT_DIR}/{rid}/{p.name}" for p in paths],
        "git": dict(zip(("sha", "dirty"), git_state(), strict=True)),
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "files": {f: sha256_file(out / f) for f in ("report.parquet", "run_card.yaml")},
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(yaml.safe_dump(summary, sort_keys=False))
    print(f"report {out}; figures {paths[0].parent}", flush=True)


def main() -> int:
    for name, (floor_id, count, load) in TABLES.items():
        report(name, floor_id, count, load)
    return 0


if __name__ == "__main__":
    sys.exit(main())
