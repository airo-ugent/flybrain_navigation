"""Closed-loop directional criterion (docs/04 E3 "Closed-loop criterion", section 1.2 reliability rule).

The criterion holds against a rung (K = 49) if the connectome's statistic exceeds that rung's 80th
percentile (numpy's linear interpolation); it is not a rank test. The statistic is an instance's mean pSPL
over the H1 conditions; below K = 49 the outcome is descriptive only. Episode count: the paired
connectome-minus-instance differences measured on two disjoint halves of the pilot episodes give the noise
SD of their mean; the count is the planned 30 per condition, raised until that SD falls below 25% of
max(null SD, Delta), at most 90. The closed-loop floor (D2): the rung's median instance must beat u_goal
alone in median pSPL, else closed loop is estimation.
"""

from __future__ import annotations

import numpy as np

PERCENTILE = 80.0
NOISE_SHARE = 0.25
K_RUNG = 49
EPISODES = 30  # per condition, docs/04 E3
EPISODES_CAP = 90  # docs/04 1.2


def holds(s0: float, null: np.ndarray) -> bool:
    """True if s0 is strictly above the rung's 80th percentile."""
    return bool(s0 > np.percentile(np.asarray(null, dtype=np.float64), PERCENTILE))


def drop_from_nominal(nominal: np.ndarray, degraded: np.ndarray) -> np.ndarray:
    """Each instance's drop from nominal, reported beside the criterion."""
    return np.asarray(nominal, dtype=np.float64) - np.asarray(degraded, dtype=np.float64)


def reliable(noise_sd: float, null_sd: float, delta: float) -> bool:
    """Reliability rule: paired-difference noise SD below 25% of max(null SD, Delta)."""
    return noise_sd < NOISE_SHARE * max(null_sd, delta)


def statistic(pspl_by_condition: dict[str, np.ndarray], h1: list[str]) -> float:
    """One instance's statistic: mean over the H1 conditions of its mean episode pSPL."""
    return float(np.mean([np.mean(pspl_by_condition[c]) for c in h1]))


def criterion(s0: float, rungs: dict[str, np.ndarray]) -> dict[str, dict]:
    """Per rung: K, its 80th percentile, whether s0 lies above it, the criterion (None below K = 49) and
    whether K is short of 49."""
    out = {}
    for r, v in rungs.items():
        above = holds(s0, v)
        out[r] = {"K": len(v), "p80": float(np.percentile(np.asarray(v, dtype=np.float64), PERCENTILE)),
                  "above_p80": above, "holds": above if len(v) >= K_RUNG else None,
                  "descriptive": len(v) < K_RUNG}  # fmt: skip
    return out


def split_half_noise_sd(a: np.ndarray, b: np.ndarray) -> float:
    """Noise SD of the paired difference over both halves: RMS(a - b) / 2 over instances.

    a and b (one value per instance) are each instance's mean paired difference on two disjoint, equal
    halves of the episodes; with equal expectations Var(a - b) = 2 s_half^2 and the whole set's SD is
    s_half / sqrt(2). Raises if the halves differ in shape (no broadcasting).
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"halves differ in shape: {a.shape} against {b.shape}")
    return float(np.sqrt(np.mean((a - b) ** 2)) / 2)


def episode_count(noise_sd: float, n: int, null_sd: float, delta: float) -> tuple[int, bool]:
    """(episodes per condition, at the cap): noise from n episodes, scaled as 1 / sqrt(episodes)."""
    target = NOISE_SHARE * max(null_sd, delta)
    need = int(np.floor(n * (noise_sd / target) ** 2)) + 1
    return min(max(EPISODES, need), EPISODES_CAP), need > EPISODES_CAP


def beats_goal(rung: np.ndarray, goal: np.ndarray) -> bool:
    """Closed-loop floor: the rung's median instance pSPL above u_goal alone's median episode pSPL."""
    return bool(np.median(rung) > np.median(goal))
