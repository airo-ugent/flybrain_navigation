"""T4 conditions on the open-loop front-end cache (docs/04 1.7, docs/05 2.8; interfaces/degradations.py).

A condition's visual stream is cached once per episode under the name of the condition that defines it:
lost cameras select their W, column conditions act on the sampled columns before adaptation, and a render
condition is its own render's stream (named by the render's condition, as the pilot names them). Read-time
conditions act on the cached nominal stream: latency on the currents, scan conditions on the scans the
range encoders read; T4.6 reads T4.4's visual stream. Random patterns are seeded by condition, run seed and
the episode's seeds (blocks.seeds: a T1 episode's episode_seed, a loop-room episode's room and people seeds),
so a re-render of an episode is degraded the same way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from flybrain.interfaces.degradations import CAMERAS, REGISTRY, lost_sampler, rng
from flybrain.openloop import cache
from flybrain.openloop.blocks import SEEDS, seeds

CACHE_ROOT = Path(__file__).resolve().parents[2] / "data" / "derived" / "frontend_cache"
# A column condition whose function changed after its streams were cached gets a new stream directory; the
# old ones stay in place. T4.S-flicker: the gain on covered columns only (sprint 9 review).
STREAM_DIR = {"T4.S-flicker": "T4.S-flicker.2"}


def root_for(episode: Path) -> Path:
    """Cache root of an episode (the pilot's rule: ego renders named after their nominal episode go under
    their batch)."""
    return CACHE_ROOT if episode.name.startswith(episode.parent.name) else CACHE_ROOT / episode.parent.name


def streams(episode: Path) -> dict:
    """The recorded streams the conditions and the pairing read (time, scans, pose, render, the seeds)."""
    with np.load(Path(episode) / "streams.npz", allow_pickle=False) as z:
        return {k: z[k] for k in ("t", "scan", "odom_pose", "condition")} | {k: z[k] for k in SEEDS if k in z}


def episode_rng(cond: str, seed: int, z: dict) -> np.random.Generator:
    """The pattern generator of ``cond`` on the episode with streams ``z``."""
    return rng(cond, seed, *seeds(z))


def stream_of(cond: str, z: dict) -> str:
    """The cached visual stream a condition reads on an episode with streams ``z``."""
    rendered = str(z["condition"])
    d = REGISTRY[cond]
    if d.render or rendered != "nominal":
        if cond not in (rendered, "nominal"):
            raise ValueError(f"{cond} on a {rendered} render: renders carry only their own condition")
        return rendered
    if d.lost == CAMERAS:
        return "T4.4"
    return cond if d.columns or d.lost else "nominal"


def lost_camera(lost: tuple[str, ...]) -> str | list[str] | None:
    """A lost-camera set as the cache manifests and the pilot configs name it: None, one camera id (the form
    of the first pilots), or a list of several."""
    return lost[0] if len(lost) == 1 else list(lost) or None


def build(episode: Path, m, fe, op, cond: str, git: dict, seed: int) -> Path:
    """Cache the visual stream ``cond`` reads on ``episode`` (reused when present); return its directory."""
    episode = Path(episode)
    z = streams(episode)
    name = stream_of(cond, z)
    d = REGISTRY[name]
    sampler, degrade = lost_sampler(m, d.lost), None
    if d.columns:
        record = {"id": name, "function": d.columns.__name__, "params": d.params, "seed": seed}
        degrade = (record, lambda c: d.columns(c, sampler.covered, episode_rng(name, seed, z), _period(z)))
    return cache.build(
        episode, m, fe, op, STREAM_DIR.get(name, name), lost_camera(d.lost), root_for(episode), git,
        sampler=sampler, degrade=degrade,
    )  # fmt: skip


def currents(path: Path, cond: str, z: dict, seed: int) -> np.ndarray:
    """Cached currents (T, n) of a condition's stream with its read-time transform (latency) applied."""
    c, _ = cache.read(path, mmap=True)
    d = REGISTRY[cond]
    cur = np.asarray(c["currents"])
    if d.currents is None:
        return cur
    return d.currents(cur, c["grey_current"].astype(cur.dtype), episode_rng(cond, seed, z), _period(z))


def scans(cond: str, z: dict, seed: int) -> np.ndarray:
    """(T, 2, rays) scans as the range encoders read them under ``cond`` (never L0's)."""
    d = REGISTRY[cond]
    if d.scans is None:
        return z["scan"]
    return d.scans(z["scan"], episode_rng(cond, seed, z), _period(z))


def _period(z: dict) -> float:
    return float(z["t"][1] - z["t"][0])
