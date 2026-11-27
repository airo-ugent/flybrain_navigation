"""The registered DN handicap and its D2 null calibration (docs/04 E3 step 4; docs/06 section 6, where the
test is named nominal_matched.py).

Outside the rung's 5th to 95th nominal percentile the higher-nominal side is handicapped down to the
other's nominal level: a connectome above the band to the rung median; below it, each rung instance to the
connectome's level; the unadjusted I_deg is then ranked (analysis.rank_test). The handicap is Gaussian
noise on the standardised DN features, DN subsampling the sensitivity; its level is read off the curve of
I_nom against level on nominal pilot blocks. The test decides only if the null calibration passes both
ways: the highest-nominal pilot instances handicapped to their rung median, and the lowest ranked against
the instances above their level handicapped to it, each average a percentile of 0.5 +- 0.1 (design).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from analysis.nominal_adjust import in_band
from analysis.rank_test import effect

TOP = 4  # instances per direction (design); at most half the rung
TOL = 0.1  # around a mean percentile of 0.5 (design)


def gaussian(x: np.ndarray, level: float, sd: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """x plus Gaussian noise of ``level`` feature SDs (sd: per-feature scale on nominal blocks)."""
    return x + level * sd * rng.standard_normal(x.shape)


def subsample(x: np.ndarray, level: float, order: np.ndarray) -> np.ndarray:
    """x with a ``level`` share of its DN columns dropped, the first kept in a fixed random ``order``."""
    return x[:, np.sort(order[: max(1, round((1.0 - level) * x.shape[1]))])]


def level_for(levels: np.ndarray, curve: np.ndarray, target: float) -> float:
    """Smallest level at which the curve (I_nom against increasing level) falls to ``target``, by linear
    interpolation; 0 if it starts at or below it, nan if it never gets there."""
    levels, curve = np.asarray(levels, dtype=np.float64), np.asarray(curve, dtype=np.float64)
    if curve[0] <= target:
        return 0.0
    hit = np.flatnonzero(curve <= target)
    if not len(hit):
        return float("nan")
    j = hit[0]
    f = (curve[j - 1] - target) / (curve[j - 1] - curve[j])
    return float(levels[j - 1] + f * (levels[j] - levels[j - 1]))


def target(i0_nom: float, null_nom: np.ndarray) -> dict | None:
    """Which side the test handicaps and to what nominal level; None inside the band."""
    if in_band(i0_nom, null_nom):
        return None
    if i0_nom > np.median(null_nom):
        return {"side": "connectome", "nominal": float(np.median(null_nom))}
    return {"side": "instances", "nominal": float(i0_nom)}


def calibration(nom: np.ndarray, deg: np.ndarray, deg_at: Callable[[int, float], float]) -> dict:
    """Null calibration on one rung's pilot instances (I_nom, unadjusted I_deg); deg_at(i, t) is instance
    i's I_deg handicapped to nominal level t (nan if the curve never reaches t, which fails it). Each of
    the k lowest is ranked against the instances whose I_nom is above its own, handicapped to it."""
    nom, deg = np.asarray(nom, dtype=np.float64), np.asarray(deg, dtype=np.float64)
    order, k, med = np.argsort(nom), min(TOP, len(nom) // 2), float(np.median(nom))
    high = [(deg_at(i, med), np.delete(deg, i)) for i in order[-k:]]
    low = [(deg[i], np.array([deg_at(j, nom[i]) for j in np.flatnonzero(nom > nom[i])])) for i in order[:k]]
    reached = not any(np.isnan(s0).any() or np.isnan(v).any() for s0, v in high + low)
    pct = [float(np.mean([effect(s0, v)["percentile"] for s0, v in side])) for side in (high, low)]
    out = {"k": int(k), "reached": reached, "highest_to_median": pct[0], "lowest_against_matched": pct[1]}
    return out | {"passes": bool(reached and all(abs(v - 0.5) <= TOL for v in pct))}
