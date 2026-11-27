"""Procedural textures for the twin's floors and walls: a training set and a held-out set (T4.8) [design].

numpy only; ``build`` writes them once as PNG to data/derived/twin_textures/<hash>/ with a manifest of
the spec (the hash is of the spec) and each file's SHA-256, and reuses that directory afterwards.
The renderer projects them in world space (OmniPBR ``project_uvw``), so a wall shows the texture's
pattern along one axis.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data" / "derived" / "twin_textures"
SIZE = 256
SEED = 0
# name: (set, kind, parameters)
SPEC = {
    "plain": ("train", "noise", {"base": 0.62, "amp": 0.05, "cells": 8}),
    "checker": ("train", "checker", {"cells": 8, "lo": 0.45, "hi": 0.7}),
    "planks": ("train", "planks", {"n": 8, "base": 0.55, "amp": 0.12}),
    "speckle": ("train", "noise", {"base": 0.55, "amp": 0.15, "cells": 64}),
    "bold-checker": ("heldout", "checker", {"cells": 2, "lo": 0.1, "hi": 0.95}),
    "diagonal": ("heldout", "diagonal", {"n": 6, "lo": 0.15, "hi": 0.85}),
    "blotch": ("heldout", "noise", {"base": 0.5, "amp": 0.45, "cells": 4}),
}


def names(kind_set: str) -> list[str]:
    """Texture names of one set ("train" or "heldout"), in SPEC order."""
    return [n for n, (s, _, _) in SPEC.items() if s == kind_set]


def image(name: str) -> np.ndarray:
    """(SIZE, SIZE) grey texture in [0, 1], tileable."""
    _, kind, p = SPEC[name]
    rng = np.random.default_rng([SEED, list(SPEC).index(name)])
    y, x = np.indices((SIZE, SIZE)) / SIZE
    if kind == "checker":
        return np.where((np.floor(x * p["cells"]) + np.floor(y * p["cells"])) % 2 == 0, p["lo"], p["hi"])
    if kind == "diagonal":
        return np.where(np.floor((x + y) * p["n"]) % 2 == 0, p["lo"], p["hi"])
    if kind == "planks":
        row = np.floor(y * p["n"]).astype(int)
        return p["base"] + p["amp"] * (rng.random(p["n"])[row] - 0.5) + 0.03 * np.sin(2 * np.pi * 24 * x)
    coarse = rng.random((p["cells"], p["cells"]))  # value noise, bilinear, wraps around
    gx, gy = x * p["cells"], y * p["cells"]
    i, j = np.floor(gx).astype(int), np.floor(gy).astype(int)
    fx, fy = gx - i, gy - j
    c = p["cells"]
    v = (
        coarse[j % c, i % c] * (1 - fx) * (1 - fy)
        + coarse[j % c, (i + 1) % c] * fx * (1 - fy)
        + coarse[(j + 1) % c, i % c] * (1 - fx) * fy
        + coarse[(j + 1) % c, (i + 1) % c] * fx * fy
    )
    return np.clip(p["base"] + p["amp"] * 2 * (v - 0.5), 0.0, 1.0)


def spec_hash() -> str:
    text = json.dumps({"size": SIZE, "seed": SEED, "spec": SPEC}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def build() -> Path:
    """Write every texture as an 8-bit grey PNG under ROOT/<hash>/ (once); return the directory."""
    import yaml
    from PIL import Image

    out = ROOT / spec_hash()
    if (out / "manifest.yaml").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in SPEC:
        path = out / f"{name}.png"
        Image.fromarray(np.round(image(name) * 255).astype(np.uint8)).save(path)
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    doc = {
        "hash": out.name,
        "built_by": "sim/randomisation/textures.py",
        "size": SIZE,
        "seed": SEED,
        "spec": {k: list(v) for k, v in SPEC.items()},
        "files": files,
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return out
