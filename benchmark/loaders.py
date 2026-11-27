"""Read and write a benchmark directory (docs/06 section 4.4).

    <root>/index.yaml                   streams (schema.Stream) and the benchmark's notes
    <root>/streams/<id>.npz             the stream's arrays (schema.array_shapes)
    <root>/recordings/<rec>/cam_<k>.npz frames ("images", (N, 150, 240, 3) uint8) of each base fisheye
    <root>/splits/<name>.yaml           schema.Split
    <root>/nulls.yaml                   the shipped instance scores: name -> rung and scores

Until the real recordings exist, twin episodes (their cam_<k>.npz) stand in under recordings/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from benchmark import splits
from benchmark.schema import CAMERAS, Split, Stream, check_arrays
from flybrain.connectome.sources import sha256_file


def write_stream(root: Path, arrays: dict[str, np.ndarray], **fields) -> Stream:
    """Save ``arrays`` as streams/<id>.npz and return its checked record."""
    path = root / "streams" / f"{fields['id']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    s = Stream(**fields, n_steps=len(arrays["t"]), sha256=sha256_file(path))
    check_arrays(s, arrays)
    return s


def write_yaml(path: Path, doc: dict) -> None:
    """Write ``doc`` as YAML in key order, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def load_index(root: Path) -> list[Stream]:
    """The streams of the index; ids are unique."""
    streams = [Stream(**s) for s in yaml.safe_load((root / "index.yaml").read_text())["streams"]]
    if len({s.id for s in streams}) != len(streams):
        raise ValueError("duplicate stream ids")
    return streams


def load_split(root: Path, name: str, streams: list[Stream]) -> Split:
    """splits/<name>.yaml, checked against the streams."""
    split = Split(**yaml.safe_load((root / "splits" / f"{name}.yaml").read_text()))
    splits.check(split, streams)
    return split


def arrays(root: Path, s: Stream) -> dict[str, np.ndarray]:
    """The stream's arrays, hash and shapes checked."""
    path = root / "streams" / f"{s.id}.npz"
    if sha256_file(path) != s.sha256:
        raise ValueError(f"{path}: SHA-256 differs from the index")
    with np.load(path) as f:
        out = {k: f[k] for k in f.files}
    check_arrays(s, out)
    return out


def frames(root: Path, s: Stream, idx: np.ndarray) -> np.ndarray:
    """(n, 4, 150, 240, 3) uint8 frames of the stream's recording at ``idx``, cameras in CAMERAS order;
    a lost camera's frames are returned too (the condition acts in the eye sampler)."""
    rec = root / "recordings" / s.recording
    return np.stack([np.load(rec / f"cam_{k}.npz")["images"][idx] for k in CAMERAS], 1)


def load_nulls(root: Path) -> dict:
    """nulls.yaml: {instance: {"rung": str, "scores": {statistic: value}}}."""
    return yaml.safe_load((root / "nulls.yaml").read_text())["instances"]
