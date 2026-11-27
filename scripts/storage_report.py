#!/usr/bin/env python3
"""Storage and stale-directory inventory of the data root; prints markdown, reads and deletes nothing else.

Usage: python3 -I scripts/storage_report.py      (standard library only, CPU; takes a minute)
Sections: sizes against the lean budget, the front-end cache split, and deletion candidates (names
starting with stale- or zz-, run directories without a results file, directories a decision record calls
superseded or stale, manifests with a "supersedes" field, ladder instances of an older version), each with
size, age and what still points at it. The list is candidates: sentence matching over-reaches (a token in a
sentence that also names its successor, or an id shared by two families), so read each row before deleting.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path

ROOT = Path(os.environ.get("FLYBRAIN_DATA", Path.home() / "data" / "flybrain"))
REPO = Path(__file__).resolve().parent.parent
GB = 1e9
RESULTS = ("results.yaml", "results.json", "result.json")
BY = re.compile(r"(?:supersed\w*|replaced) by\W+(\S+)", re.I)
WORDS = re.compile(
    r"supersed|stale|left in place|stay on disk|stays on disk|remain on disk|kept on disk", re.I
)
TOKEN = re.compile(r"\b[0-9a-f]{16}\b|\b\d{8}T\d{6}Z\b")
# Lean budget of docs/decisions/wp0-workstation-record.md (Paper A, GB), with the data directories counted
# against each line (this mapping is the inventory's own; the record does not give one).
BUDGET = [
    (
        "Connectome data, flyvis, eye map",
        100,
        [
            "raw",
            "derived/flyvis",
            "derived/input_map",
            "derived/vpn_interface",
            "derived/vpn_interface_flywire",
            "derived/malecns_neuropil_counts",
            "derived/ol_units",
            "derived/ol_units_edges",
            "derived/eye_sampler",
            "derived/descriptors",
            "descriptors",
        ],
    ),
    ("Graphs (ladder instances)", 50, ["derived/ladder", "derived/ladder_floor", "ladder"]),
    (
        "Front-end cache",
        600,
        ["derived/frontend_cache", "frontend_cache", "derived/t4_conditions", "derived/range_encoders"],
    ),
    (
        "DN-pool and RO-all states",
        400,
        [
            "derived/openloop_pilot",
            "derived/leak_checks",
            "derived/D2_pilot_stats",
            "derived/E1_engine_gate",
            "derived/E1_regime_check",
            "derived/E5_lesions",
            "states",
        ],
    ),
    (
        "Simulated streams, labels",
        300,
        [
            "derived/twin_batches",
            "derived/twin_episodes",
            "derived/twin_gate",
            "derived/twin_textures",
            "derived/render_parity",
            "derived/closed_loop",
            "derived/closed_loop_batch",
            "derived/closed_loop_bundle",
            "derived/closed_loop_scores",
            "derived/teacher_labels",
            "derived/il_gru",
            "derived/ppo_gru",
            "derived/E7_il",
            "derived/D1_gates",
            "derived/D1_gates_bcd",
            "derived/flyvis_device_parity",
            "derived/time_scaling",
        ],
    ),
    ("Real recordings, Paper A", 400, ["recordings"]),
    (
        "Benchmark, tracker, software, logs",
        800,
        [
            "derived/benchmark_reference",
            "derived/benchmark_standin",
            "benchmark_staging",
            "sim",
            "logs",
            "mlruns",
            "figures",
            "animations",
            "status",
            "cache",
        ],
    ),
]


def tree(path: Path) -> dict[int, list[int]]:
    """inode -> [size, links found, st_nlink] for every file below directory path (symlinks not followed)."""
    inodes: dict[int, list[int]] = {}
    stack = [path]
    while stack:
        with os.scandir(stack.pop()) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                    continue
                st = e.stat(follow_symlinks=False)
                rec = inodes.setdefault(st.st_ino, [st.st_size, 0, st.st_nlink])
                rec[1] += 1
    return inodes


def size(path: Path) -> tuple[int, int]:
    """(bytes in the tree, bytes freed by deleting it); a hard link frees only if all links are inside."""
    inodes = tree(path)
    return sum(r[0] for r in inodes.values()), sum(r[0] for r in inodes.values() if r[1] >= r[2])


def union_size(paths: list[Path]) -> int:
    """Bytes of the directory trees together (plain files skipped), a file hard-linked between them once."""
    inodes: dict[int, list[int]] = {}
    for p in paths:
        if p.is_dir():
            inodes.update(tree(p))
    return sum(r[0] for r in inodes.values())


def human(n: float) -> str:
    return f"{n / GB:.1f} GB" if n >= GB else f"{n / 1e6:.1f} MB"


def children(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_dir())


def budget_section() -> list[str]:
    sizes = {p.name: size(p)[0] for p in ROOT.iterdir() if p.is_dir()}
    out = ["## Top-level directories", "", "| Directory | Size |", "|---|---|"]
    out += [f"| {k} | {human(v)} |" for k, v in sorted(sizes.items(), key=lambda kv: -kv[1])]
    out += [
        "",
        f"Total {human(union_size(list(ROOT.iterdir())))} with hard-linked files counted once "
        f"(the sim venv and the uv cache share files; the rows add up to {human(sum(sizes.values()))}).",
        "",
        "## Against the lean budget (Paper A)",
        "",
        "| Budget line | Budget | Used | Directories counted |",
        "|---|---|---|---|",
    ]
    for name, gb, dirs in BUDGET:
        used = union_size([ROOT / d for d in dirs])
        out.append(f"| {name} | {gb} GB | {human(used)} | {', '.join(dirs)} |")
    every = [ROOT / d for _, _, ds in BUDGET for d in ds]
    out += [f"| **Total** | 2,500 GB (record: about 2.5 TB) | {human(union_size(every))} | |", ""]
    out += [
        "## Per experiment: derived, figures, animations",
        "",
        "| Directory | Size | Runs |",
        "|---|---|---|",
    ]
    for top in ("derived", "figures", "animations"):
        for p in sorted(children(ROOT / top), key=lambda q: -size(q)[0]):
            out.append(f"| {top}/{p.name} | {human(size(p)[0])} | {len(children(p))} |")
    out += ["", "## Runs of 1 GB or more", "", "| Run | Size | Age (days) |", "|---|---|---|"]
    runs = [r for e in children(ROOT / "derived") for r in children(e)]
    for r, s in sorted(((r, size(r)[0]) for r in runs), key=lambda x: -x[1]):
        if s >= GB:
            out.append(f"| {r.relative_to(ROOT)} | {human(s)} | {age(r):.1f} |")
    return [*out, ""]


def frontend_section() -> list[str]:
    """Split the front-end cache by nominal against degraded streams and by activity, columns, currents."""
    kinds = {"activity.npy": "activity", "columns.npy": "columns", "currents.npy": "currents"}
    tab: dict[tuple[str, str], int] = {}
    batches: dict[str, int] = {}
    seen: set[int] = set()
    for cache in (ROOT / "derived" / "frontend_cache", ROOT / "frontend_cache"):
        for dirpath, _, files in os.walk(cache):
            stream = "nominal" if os.path.basename(dirpath) == "nominal" else "degraded"
            for f in files:
                st = os.lstat(os.path.join(dirpath, f))
                if st.st_ino in seen:
                    continue
                seen.add(st.st_ino)
                k = (stream if "activity.npy" in files else "other", kinds.get(f, "other"))
                tab[k] = tab.get(k, 0) + st.st_size
                if k[0] != "other":
                    batch = re.sub(r"-e\d+.*", "", os.path.relpath(dirpath, cache).split(os.sep)[-2])
                    batches[batch] = batches.get(batch, 0) + st.st_size
    out = [
        "## Front-end cache split (derived/frontend_cache plus frontend_cache)",
        "",
        "| Streams | activity | columns | currents | other (grey current, manifests, flyvis cache) | Total |",
        "|---|---|---|---|---|---|",
    ]
    for s in ("nominal", "degraded", "other"):
        row = [tab.get((s, k), 0) for k in ("activity", "columns", "currents", "other")]
        out.append(f"| {s} | " + " | ".join(human(v) for v in row) + f" | {human(sum(row))} |")
    tot = [
        sum(v for (s, k), v in tab.items() if k == kind)
        for kind in ("activity", "columns", "currents", "other")
    ]
    out.append("| **all** | " + " | ".join(human(v) for v in tot) + f" | {human(sum(tot))} |")
    out += ["", "Per episode batch (stream files only):", "", "| Batch | Size |", "|---|---|"]
    out += [f"| {b} | {human(v)} |" for b, v in sorted(batches.items())]
    return [*out, ""]


def age(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 86400


def read(p: Path) -> str:
    return p.read_text(errors="replace")


def mlflow_db() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{ROOT / 'mlruns' / 'mlflow.db'}?mode=ro", uri=True)


def mlflow_strings() -> list[tuple[str, str, str]]:
    """(run name, lifecycle stage, all searchable text) of every MLflow run."""
    db = mlflow_db()
    runs = []
    for uuid, name, stage, uri in db.execute(
        "select run_uuid, name, lifecycle_stage, artifact_uri from runs"
    ):
        vals = [r[0] for r in db.execute("select value from tags where run_uuid=?", (uuid,))]
        vals += [r[0] for r in db.execute("select value from params where run_uuid=?", (uuid,))]
        runs.append((name or uuid, stage, " ".join([uri or ""] + [v or "" for v in vals] + [name or ""])))
    return runs


def record_evidence() -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    """token -> (record, sentence) where a record calls it superseded or stale; token -> files naming it."""
    docs = [*sorted((REPO / "docs" / "decisions").glob("*.md")), REPO / "docs" / "status" / "progress.md"]
    said: dict[str, list[tuple[str, str]]] = {}
    mentions: dict[str, set[str]] = {}
    for d in docs:
        text = read(d)
        for t in set(TOKEN.findall(text)):
            mentions.setdefault(t, set()).add(d.name)
        for sentence in re.split(r"(?<=[.;])\s+|\n\n|\n(?=\|)", text):
            if WORDS.search(sentence):
                successors = {t for m in BY.finditer(sentence) for t in TOKEN.findall(m.group(1))}
                for t in set(TOKEN.findall(sentence)) - successors:  # "X is superseded by Y" names X only
                    said.setdefault(t, []).append(
                        (d.name, " ".join(sentence.split())[:110].replace("|", "/"))
                    )
    return said, {t: len(v) for t, v in mentions.items()}


def tagged_section() -> list[str]:
    """MLflow runs tagged superseded, with the data directories that carry their id."""
    db = mlflow_db()
    rows = db.execute(
        "select r.name, r.lifecycle_stage, t.value from runs r join tags t on t.run_uuid=r.run_uuid "
        "and t.key='superseded'"
    ).fetchall()
    names = [
        p.name
        for top in ("derived", "figures", "animations")
        for e in children(ROOT / top)
        for p in [e, *children(e)]
    ]
    out = [
        "## MLflow runs tagged superseded",
        "",
        "| Run | Stage | Directories carrying its id | Tag |",
        "|---|---|---|---|",
    ]
    for name, stage, why in sorted(rows):
        toks = TOKEN.findall(name) or [re.sub(r"^.*?(\d{8}T\d{6}).*$", r"\1", name)]
        here = [n for n in names if any(t in n for t in toks)]
        out.append(f"| {name} | {stage} | {', '.join(here) or 'none'} | {why} |")
    return [*out, ""]


def candidates_section() -> list[str]:
    said, mentions = record_evidence()
    runs = mlflow_strings()
    cands: dict[Path, list[str]] = {}

    def add(p: Path, why: str) -> None:
        cands.setdefault(p, []).append(why)

    for top in ("derived", "figures", "animations"):
        base = ROOT / top
        for exp in children(base):
            for p in [exp, *children(exp)]:
                if p.name.startswith(("stale-", "zz-")):
                    add(p, "name")
                for t in set(TOKEN.findall(p.name)):
                    if t in said and p != exp:
                        add(p, "record: " + said[t][0][0])
            runs_here = children(exp)
            have = [r for r in runs_here if any((r / f).exists() for f in RESULTS)]
            if len(have) * 2 >= len(runs_here) > 0:  # the family keeps a results file per run
                for r in runs_here:
                    if r not in have and not r.name.startswith(("stale-", "zz-")):
                        add(r, "partial")
            for r in runs_here:
                for m in ("manifest.yaml", "run_card.yaml"):
                    if (r / m).exists() and re.search(r"(?m)^\s*supersedes:\s*\S", read(r / m)):
                        add(r, "manifest supersedes")
    for rung in children(
        ROOT / "derived" / "ladder"
    ):  # instances of a ladder version older than the rung's newest
        ver = {
            i: (re.findall(r"ladder/(\d+\.\d+)", read(i / "manifest.yaml")) or ["0"])[0]
            for i in children(rung)
            if (i / "manifest.yaml").exists()
        }
        for i, v in ver.items():
            if v != max(ver.values(), key=lambda s: tuple(map(int, s.split(".")))):
                add(i, f"ladder/{v}, older than the rung's newest")
    manifests = sum(1 for c in cands.values() if "manifest supersedes" in c)
    out = [
        "## Deletion candidates",
        "",
        f"Directories whose manifest has a supersedes field: {manifests}.",
        "",
        "Reasons: `name` (stale- or zz-), `partial` (no results file where the family has them), "
        "`record: <file>` "
        "(a decision record names the token near supersed, stale, left in place), `manifest supersedes`. "
        "Records: files naming the directory; MLflow: runs whose name, tags, params or artifact path name it "
        "(deleted ones in brackets). Freed: bytes deleting the directory returns (hard links count once).",
        "",
        "| Path | Size | Freed | Age (days) | Reasons | Records | MLflow | First record sentence |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p, why in sorted(cands.items(), key=lambda kv: -size(kv[0])[1]):
        s, freed = size(p)
        toks = TOKEN.findall(p.name) or [p.name]
        recs = max([mentions.get(t, 0) for t in toks] + [0])
        hit = [r for r in runs if any(t in r[2] for t in toks)]
        gone = sum(1 for r in hit if r[1] == "deleted")
        evidence = next((said[t][0] for t in toks if t in said), ("", ""))
        out.append(
            f"| {p.relative_to(ROOT)} | {human(s)} | {human(freed)} | {age(p):.1f} | "
            f"{'; '.join(sorted(set(why)))} "
            f"| {recs} | {len(hit) - gone} ({gone}) | {evidence[1]} |"
        )
    return [*out, ""]


def main() -> None:
    print(f"# Storage inventory of {ROOT}\n")
    for part in (budget_section, frontend_section, tagged_section, candidates_section):
        print("\n".join(part()))


if __name__ == "__main__":
    main()
