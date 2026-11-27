"""Scene blocks of an episode batch (docs/04 section 1.4: a scene block is one episode in simulation).

Other renders of a nominal episode (a shifted condition, the ego-motion-only re-render) are paired with it by
its seeds (``seeds``) and must follow its trajectory; they share its labels and its block.
"""

from __future__ import annotations

import numpy as np

POSE_TOL = 1e-3  # m or rad: a paired render follows the same trajectory
SEEDS = ("episode_seed", "room_seed", "people_seed")  # the stream fields that key an episode


def seeds(z) -> tuple[int, ...]:
    """The seeds that key an episode's streams: a T1 episode's episode_seed (sim/tasks/t1_batch.py), else a
    loop-room episode's room and people seeds (the batches before PI decision 26)."""
    if "episode_seed" in z:
        return (int(z["episode_seed"]),)
    return int(z["room_seed"]), int(z["people_seed"])


def partner(z: dict, nominal: list[dict]) -> int:
    """Index in ``nominal`` of the episode ``z`` re-renders (the same seeds, the same poses)."""
    key = seeds(z)
    hits = [i for i, n in enumerate(nominal) if seeds(n) == key]
    if len(hits) != 1:
        raise ValueError(f"seeds {key} match {len(hits)} nominal episodes")
    err = np.abs(z["odom_pose"] - nominal[hits[0]]["odom_pose"]).max()
    if err > POSE_TOL:
        raise ValueError(f"seeds {key}: pose differs from its nominal episode by {err:.2g}")
    return hits[0]


def episode_blocks(lengths: list[int]) -> np.ndarray:
    """Block id per step: one block per episode."""
    return np.repeat(np.arange(len(lengths)), lengths)
