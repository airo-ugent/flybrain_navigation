"""File access shared by the connectome loaders: data roots, manifests and hashes (docs/06 section 4.1).

Downloaded tables are data, never code: the loaders read Feather, Parquet and NumPy files with
pyarrow and ``numpy.load(allow_pickle=False)`` only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
RAW_ROOT = DATA_ROOT / "raw"
MANIFESTS = DATA_ROOT / "manifests"


class MissingTablesError(FileNotFoundError):
    """Raised when a table a loader cannot do without is absent; lists every missing table."""

    def __init__(self, dataset: str, root: Path, missing: Iterable[str]):
        self.missing = tuple(missing)
        super().__init__(f"{dataset}: missing required tables under {root}: {', '.join(self.missing)}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def manifest_hashes(manifest: Path | None) -> dict[str, str]:
    """Map file basename to the SHA-256 recorded in a data/manifests YAML file (empty if absent)."""
    if manifest is None or not manifest.is_file():
        return {}
    doc = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    return {Path(f["path"]).name: f["sha256"] for f in doc.get("files", []) if "sha256" in f}


def record_sources(
    root: Path, names: Iterable[str], manifest: Path | None, verify: bool
) -> dict[str, str | None]:
    """Return {file name: SHA-256} for the files a loader read.

    The hash comes from the manifest; with ``verify`` the file is hashed and must match it (a file
    without a manifest entry is then hashed and recorded as is).
    """
    pinned = manifest_hashes(manifest)
    out: dict[str, str | None] = {}
    for name in sorted(names):
        expected = pinned.get(name)
        if verify:
            actual = sha256_file(root / name)
            if expected is not None and actual != expected:
                raise ValueError(f"{root / name}: SHA-256 {actual} does not match manifest {expected}")
            out[name] = actual
        else:
            out[name] = expected
    return out
