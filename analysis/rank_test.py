"""Rank test against instances, effect sizes and Holm (docs/04 section 1.2; docs/06 section 6).

Larger is better. p = (1 + #{k : s_k >= s_0}) / (K + 1), ties counted against the connectome s_0; H2 uses
mid-ranks (a tie counts one half). The minimum p is 1 / (K + 1): 0.01 at K = 99.
"""

from __future__ import annotations

import numpy as np


def rank_p(s0: float, null: np.ndarray, midrank: bool = False) -> float:
    """Upper-tail rank p of s0 among the K instance statistics ``null``."""
    null = np.asarray(null, dtype=np.float64)
    ties = np.sum(null == s0)
    at_least = np.sum(null > s0) + (0.5 * ties if midrank else ties)
    return float((1 + at_least) / (len(null) + 1))


def lower_p(s0: float, null: np.ndarray) -> float:
    """Descriptive lower-tail rank p (the "inferior" class): (1 + #{s_k <= s_0}) / (K + 1)."""
    return rank_p(-s0, -np.asarray(null, dtype=np.float64))


def effect(s0: float, null: np.ndarray) -> dict:
    """z, percentile (share of instances below s0, ties one half) and D = s0 - median."""
    null = np.asarray(null, dtype=np.float64)
    pct = (np.sum(null < s0) + 0.5 * np.sum(null == s0)) / len(null)
    return {
        "z": float((s0 - null.mean()) / null.std(ddof=1)),
        "percentile": float(pct),
        "D": float(s0 - np.median(null)),
    }


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p values (step-down, monotone, capped at 1)."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out
