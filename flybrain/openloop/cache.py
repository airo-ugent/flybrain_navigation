"""Front-end cache of a recorded episode (docs/06 sections 2.1 and 3.1 mode 1; docs/04 section 3.5).

Per condition the episode's four fisheye streams pass once through the eye sampler (the frozen map's W,
or its W for a lost camera, docs/05 2.8), luminance adaptation, the pinned flyvis member and the VPN
current operator; columns, flyvis activity and I_k / g_fe are stored as fp16 .npy files under
<root>/<map id>/<episode>/<condition>/ with a manifest of source and file hashes and the git state of the
building run (provenance by git SHA, not module bytes).

Luminance [stand-in]: sRGB decoded to linear, Rec. 709 weights for the Rh1 weighting [verify]; divided by
the covered columns' mean low-passed at tau_ad = 1 s and scaled to the flyvis grey 0.5 (docs/05 2.4).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.frontend.flyvis_wrapper.stimuli import GREY

CAMERAS = ("C01", "C02", "C03", "C04")
REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)  # stand-in for the Rh1 weights [verify]
TAU_AD = 1.0  # s, docs/05 2.4 [design]
CHUNK = 500  # frames per sampling chunk


def luminance(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB (..., 3) -> linear luminance in [0, 1], float32."""
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ REC709


def adapt(cols: np.ndarray, covered: np.ndarray, dt: float) -> np.ndarray:
    """Covered columns of (T, 2, 721) divided by their frame mean low-passed at TAU_AD, times GREY."""
    if not covered.any():  # every camera lost (T4.4): all grey
        return cols.copy()
    m = cols[:, covered].mean(axis=1)
    a = np.exp(-dt / TAU_AD)
    lp = np.empty_like(m)
    lp[0] = m[0]
    for k in range(1, len(m)):
        lp[k] = a * lp[k - 1] + (1 - a) * m[k]
    out = cols.copy()
    out[:, covered] *= (GREY / lp)[:, None]
    return out


def episode_files(episode: Path) -> dict[str, str]:
    """SHA-256 of the episode's camera and stream files, checked against its manifest."""
    pinned = yaml.safe_load((episode / "manifest.yaml").read_text())["files"]
    got = {f"cam_{k}.npz": sha256_file(episode / f"cam_{k}.npz") for k in CAMERAS}
    got["streams.npz"] = sha256_file(episode / "streams.npz")
    bad = [f for f, h in got.items() if pinned.get(f) != h]
    if bad:
        raise ValueError(f"{episode}: {bad} differ from the episode manifest")
    return got


def sample_episode(episode: Path, sampler) -> np.ndarray:
    """Sampled columns (T, 2, 721) of the episode's four cameras, in chunks."""
    imgs = [np.load(episode / f"cam_{k}.npz")["images"] for k in sampler.cam_ids]
    return np.concatenate(
        [
            sampler.sample(np.stack([luminance(i[s : s + CHUNK]) for i in imgs], axis=1))
            for s in range(0, len(imgs[0]), CHUNK)
        ]
    )


def write(out: Path, arrays: dict[str, np.ndarray], manifest: dict) -> Path:
    """Write arrays as .npy and manifest.yaml (with file hashes) atomically into ``out``."""
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for k, x in arrays.items():
        np.save(tmp / f"{k}.npy", x, allow_pickle=False)
    files = {f"{k}.npy": sha256_file(tmp / f"{k}.npy") for k in arrays}
    doc = {**manifest, "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"), "files": files}
    (tmp / "manifest.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    tmp.rename(out)
    return out


def read(path: Path, mmap: bool = False) -> tuple[dict[str, np.ndarray], dict]:
    """Arrays and manifest of a cache directory; every file hash is checked."""
    doc = yaml.safe_load((path / "manifest.yaml").read_text())
    for f, h in doc["files"].items():
        if sha256_file(path / f) != h:
            raise ValueError(f"{path / f}: SHA-256 differs from the cache manifest")
    mode = "r" if mmap else None
    return {f[:-4]: np.load(path / f, mmap_mode=mode, allow_pickle=False) for f in doc["files"]}, doc


def build(
    episode: Path, m, fe, op, condition: str, lost, root: Path, git: dict, sampler=None, degrade=None
) -> Path:
    """Cache one condition of ``episode`` (reused if present with the same sources); ``git`` (git_sha,
    git_dirty of the run card) goes into the manifest. ``sampler`` replaces ``m.sampler(lost)`` (several
    lost cameras), and ``degrade`` = (record, fn) applies fn to the sampled columns before adaptation
    (flybrain/openloop/conditions.py)."""
    episode = Path(episode)
    sampler = m.sampler(lost) if sampler is None else sampler
    sources = {
        "episode": episode.name,
        "episode_files": episode_files(episode),
        "input_map": {"id": m.map_id, **m.hashes()},
        "sampler_W_sha256": sampler.sha256(),
        "flyvis": fe.provenance(),
        "condition": condition,
        "lost_camera": lost,
        "luminance": {"weights": REC709.tolist(), "tau_ad_s": TAU_AD, "grey": GREY, "transfer": "sRGB"},
    }
    if degrade is not None:
        sources["degradation"] = degrade[0]
    out = Path(root) / m.map_id / episode.name / condition
    if out.exists():
        doc = yaml.safe_load((out / "manifest.yaml").read_text())
        if doc["sources"] != sources:
            raise ValueError(f"{out} exists with other sources; it is not rewritten")
        return out
    t0 = time.perf_counter()
    dt = float(np.diff(np.load(episode / "streams.npz")["t"][:2])[0])
    cols = sample_episode(episode, sampler)
    if degrade is not None:
        cols = degrade[1](cols)
    cols = adapt(cols, sampler.covered, dt).astype(np.float32)
    act = np.transpose(fe.run(np.transpose(cols, (1, 0, 2))).data, (1, 0, 2, 3))  # (T, eyes, types, 721)
    cur = op(act)
    act0 = fe.run(np.full((2, 1, cols.shape[2]), GREY, dtype=np.float32)).data[:, 0]
    arrays = {
        "columns": cols.astype(np.float16),
        "activity": act.astype(np.float16),
        "currents": cur.astype(np.float16),
        "grey_current": op(act0).astype(np.float32),
    }
    if not np.isfinite(arrays["currents"]).all():
        raise ValueError("I_k / g_fe overflows fp16")
    manifest = {
        "built_by": "flybrain/openloop/cache.py",
        "git": git,
        "sources": sources,
        "shapes": {k: list(x.shape) for k, x in arrays.items()},
        "cell_types": list(fe.cell_types),
        "vpn_ids_sha256": hashlib.sha256(op.vpn_ids.astype("<i8").tobytes()).hexdigest(),
        "currents_are": "I_k / g_fe (docs/05 2.5), frame k after integrating image k",
        "build_wall_s": time.perf_counter() - t0,
    }
    return write(out, arrays, manifest)
