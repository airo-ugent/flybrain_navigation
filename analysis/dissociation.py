"""E5 double-dissociation statistics (docs/04 E5; H3).

``resp`` maps each function, ``loom`` and ``opt``, to its per-trial responses per condition: ``intact``,
the targeted lesion and the random lesions matched to it, every array of a function over the same trials
(common random numbers, so a function's conditions are paired by trial; the two functions' trials are
different units). I is the relative loss of a function's mean response under a lesion (larger is worse),
undefined (NaN) where the intact mean is within INTACT_MIN of zero; each I becomes z against the random
lesions' I, the SD floored at 0.1 (10% of the intact value); SI_own = z(I_own) - z(I_other) under the set
targeting ``own`` (SI_loom under the loom set, SI_opt under the LPTC set). The bootstrap resamples each
function's trials on its own, the same draw in every condition of that function. The rank of the target's
I among the random lesions', and of the connectome's z among the instances' (wiring specificity), is
``analysis.rank_test.rank_p``."""

from __future__ import annotations

import numpy as np

SD_FLOOR = 0.1
INTACT_MIN = 1.0  # [stand-in] smallest |intact mean| (Hz in E5) for which a relative loss is defined
FUNCTIONS = ("loom", "opt")
LEVEL = 0.95  # of the bootstrap interval


def impairment(intact: np.ndarray, lesioned: np.ndarray) -> float:
    """Relative loss of the mean response: (intact - lesioned) / |intact|; NaN when |intact| < INTACT_MIN."""
    a = float(np.mean(intact))
    return (a - float(np.mean(lesioned))) / abs(a) if abs(a) >= INTACT_MIN else float("nan")


def zscore(i: float, null: np.ndarray) -> float:
    """z of ``i`` against the random lesions' I, SD (ddof 1) floored at SD_FLOOR."""
    return float((i - null.mean()) / max(null.std(ddof=1), SD_FLOOR))


def scores(resp: dict, target: str, randoms: list[str]) -> dict:
    """I under the target and each random lesion, and z under the target, per function."""
    out = {}
    for f in FUNCTIONS:
        i = {c: impairment(resp[f]["intact"], resp[f][c]) for c in (target, *randoms)}
        out[f] = {"I": i, "z": zscore(i[target], np.array([i[c] for c in randoms]))}
    return out


def si(resp: dict, target: str, randoms: list[str], own: str) -> float:
    """z(I_own) - z(I_other) under the target lesion."""
    s = scores(resp, target, randoms)
    return s[own]["z"] - s[next(f for f in FUNCTIONS if f != own)]["z"]


def bootstrap_si(
    resp: dict, target: str, randoms: list[str], own: str, n: int, rng: np.random.Generator
) -> np.ndarray:
    """SI over ``n`` resamples with replacement: per function one draw of its trials, applied to every
    condition of that function."""
    out = np.empty(n)
    for b in range(n):
        draw = {}
        for f, d in resp.items():
            k = rng.integers(0, len(d["intact"]), len(d["intact"]))
            draw[f] = {c: x[k] for c, x in d.items()}
        out[b] = si(draw, target, randoms, own)
    return out


def interval(x: np.ndarray) -> tuple[float, float]:
    """Two-sided LEVEL percentile interval of the bootstrap values ``x``."""
    lo, hi = np.quantile(x, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return float(lo), float(hi)
