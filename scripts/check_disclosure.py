#!/usr/bin/env python3
"""Disclosure and data guard for tracked files (docs/06 sections 1 and 5).

Fails (exit 1) if
  - any tracked file outside private/ and references.bib contains a term from the denylist file named by
    the environment variable DISCLOSURE_DENYLIST (one term per line, case-insensitive, '#' comments);
    if the variable is unset the term scan is skipped with a notice;
  - any tracked file exceeds 1 MB;
  - anything under data/ other than data/manifests/ is tracked;
  - a tracked table (.npz .npy .parquet .feather .csv .json .h5 .rds .rdata) names the eye map (GPL)
    or its pinned commit in its path or bytes (docs/06 section 5, "no eye-map-derived table"); the
    member names of an .npz sit uncompressed in the archive, so they are covered too.
Matches are reported by file and line only; the matched term is never printed, so CI logs do not leak
the denylist. Usage: python scripts/check_disclosure.py [--repo PATH]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1_000_000
EXEMPT_PREFIXES = ("private/",)
EXEMPT_FILES = {"references.bib"}
TABLE_SUFFIXES = {".npz", ".npy", ".parquet", ".feather", ".csv", ".json", ".h5", ".rds", ".rdata"}
EYEMAP_MARKERS = (b"eyemap", b"eye_map", b"eye-map", b"99d2a431")  # 99d2a431: the pinned eye-map commit


def tracked_files(repo: Path) -> list[str]:
    """Paths in the index, without submodules (mode 160000)."""
    out = subprocess.run(["git", "ls-files", "-s", "-z"], cwd=repo, check=True, capture_output=True).stdout
    entries = [e.split("\t", 1) for e in out.decode("utf-8", "surrogateescape").split("\0") if e]
    return list(dict.fromkeys(path for mode, path in entries if not mode.startswith("160000 ")))


def load_denylist(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line.casefold() for line in lines if line and not line.startswith("#")]


def check(repo: Path, denylist: list[str] | None) -> list[str]:
    problems: list[str] = []
    for rel in tracked_files(repo):
        if rel.startswith("data/") and not rel.startswith("data/manifests/"):
            problems.append(f"{rel}: tracked under data/ outside data/manifests/")
        path = repo / rel
        if path.is_symlink() or not path.is_file():  # a symlink, or deleted in the work tree
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            problems.append(f"{rel}: {size} bytes, over the 1 MB limit")
        if path.suffix.lower() in TABLE_SUFFIXES:
            blob = rel.encode("utf-8", "surrogateescape").lower() + b"\0" + path.read_bytes().lower()
            if any(m in blob for m in EYEMAP_MARKERS):
                problems.append(
                    f"{rel}: a tracked table that refers to the eye map (GPL-derived, keep untracked)"
                )
        if denylist is None or rel in EXEMPT_FILES or rel.startswith(EXEMPT_PREFIXES):
            continue
        text = path.read_bytes().decode("utf-8", "replace").casefold()
        if not any(term in text for term in denylist):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            hits = sum(term in line for term in denylist)
            if hits:
                problems.append(f"{rel}:{lineno}: {hits} denylisted term(s)")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)

    env = os.environ.get("DISCLOSURE_DENYLIST")
    denylist = None
    if not env:
        print("check_disclosure: DISCLOSURE_DENYLIST unset; denylist scan skipped (size and data checks run)")
    else:
        dl_path = Path(env)
        if not dl_path.is_file():
            print(f"check_disclosure: DISCLOSURE_DENYLIST does not name a file: {env}", file=sys.stderr)
            return 2
        denylist = load_denylist(dl_path)
        if not denylist:
            print("check_disclosure: denylist file is empty", file=sys.stderr)
            return 2
        print(f"check_disclosure: scanning with {len(denylist)} denylisted terms")

    problems = check(args.repo, denylist)
    for p in problems:
        print(f"check_disclosure: {p}", file=sys.stderr)
    if problems:
        print(f"check_disclosure: FAILED, {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print("check_disclosure: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
