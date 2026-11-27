#!/usr/bin/env python3
"""Re-check fetched data against its manifest(s) in data/manifests/ (docs/06 section 4.1).

Usage:
  python3 -I scripts/verify_hashes.py                      every manifest in data/manifests/
  python3 -I scripts/verify_hashes.py data/manifests/X.yaml [...]
  python3 -I scripts/verify_hashes.py --quick ...          sizes only, no hashing
Exit code 0 when every file matches, 1 on any missing file or size/SHA-256 mismatch, 2 on a bad
manifest. Standard library only; the files are read, never executed.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fetch_data", HERE / "fetch_data.py")
fetch_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_data)


def verify(manifest: Path, quick: bool) -> int:
    try:
        meta, files = fetch_data.read_manifest(manifest)
    except (ValueError, OSError) as e:
        print(f"{manifest}: unreadable manifest: {e}")
        return 2
    bad = 0
    for f in files:
        p = fetch_data.DATA / f["path"]
        if f.get("sha256") is None:
            continue  # recorded as not hashable (symlink in a git checkout)
        if not p.is_file():
            print(f"  MISSING  {f['path']}")
            bad += 1
            continue
        size = p.stat().st_size
        if size != f["bytes"]:
            print(f"  SIZE     {f['path']}: {size} != {f['bytes']}")
            bad += 1
            continue
        if not quick:
            sha, _ = fetch_data.hash_file(p)
            if sha != f["sha256"]:
                print(f"  SHA256   {f['path']}: {sha} != {f['sha256']}")
                bad += 1
    mode = "sizes" if quick else "SHA-256"
    print(
        f"{manifest.name}: {meta.get('dataset')} {meta.get('version')}: {len(files) - bad}/{len(files)} "
        f"files match ({mode})"
    )
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="*", type=Path)
    ap.add_argument("--quick", action="store_true", help="check sizes only")
    a = ap.parse_args()
    paths = a.manifests or sorted(fetch_data.MANIFESTS.glob("*.yaml"))
    if not paths:
        print("no manifests found")
        return 2
    return max(verify(p, a.quick) for p in paths)


if __name__ == "__main__":
    sys.exit(main())
