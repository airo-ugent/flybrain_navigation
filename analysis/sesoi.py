"""The SESOI, the five outcome classes it keys and the D2 outcome forecast (docs/04 section 1.2 and E3
"Pilot (D2)"; docs/06 section 6, where the classes and the forecast are named outcomes.py and the interval
of D equivalence.py).

Delta = 0.2 x (best pilot rung median - median N5) in I_deg, at least 0.01; if that gap is not positive,
0.2 x (I(N6) - median N5), same floor. Rung-pilot medians only, never the connectome's pilot value.
"""

from __future__ import annotations

import numpy as np

from analysis.rank_test import holm, lower_p, rank_p

SHARE, FLOOR, ALPHA = 0.2, 0.01, 0.05
CLASSES = ("above", "significant, below the SESOI", "equivalent", "inferior", "unresolved")


def sesoi(rung_medians: dict[str, float], n5_median: float, i_n6: float) -> dict:
    """Delta from the pilot rung medians (N5 not among them), the N5 median and I(N6); with the branch."""
    best = max(rung_medians, key=rung_medians.get)
    gap = rung_medians[best] - n5_median
    branch = "best rung" if gap > 0 else "N6"
    if gap <= 0:
        gap = i_n6 - n5_median
    return {"delta": max(SHARE * gap, FLOOR), "gap": float(gap), "branch": branch, "best_rung": best}


def d_interval(s0_boot: np.ndarray, null_boot: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """90% interval of D = s0 - median(s_k): s0_boot (B,) and null_boot (B, K) are the statistics on B
    scene-block resamples; instances are resampled once per draw."""
    k = null_boot.shape[1]
    pick = rng.integers(0, k, null_boot.shape)
    d = s0_boot - np.median(np.take_along_axis(null_boot, pick, 1), 1)
    lo, hi = np.percentile(d, [5.0, 95.0])
    return float(lo), float(hi)


def outcome_class(p_holm: float, d: float, ci: tuple[float, float], delta: float, p_lower: float,
                  confounded: bool = False) -> str:  # fmt: skip
    """The registered class, by precedence; a goal-confounded rung is unresolved."""
    if confounded:
        return CLASSES[4]
    if p_holm <= ALPHA:
        return CLASSES[0] if d >= delta else CLASSES[1]
    if -delta <= ci[0] and ci[1] <= delta:
        return CLASSES[2]
    if ci[1] < -delta or p_lower <= ALPHA:
        return CLASSES[3]
    return CLASSES[4]


def forecast(rungs: dict[str, dict], delta: float, i_n6: float, k: int = 99, n: int = 4000,
             seed: int = 0) -> dict:  # fmt: skip
    """Per-rung class probabilities, P(dI_N6 <= Delta) over z ~ U(0, 3), and whether the design must be
    revised before lodging (P(unresolved) > 0.5).

    rungs: name -> {"median", "null_sd", "noise_sd"} from the pilot (each confirmatory rung, one Holm
    family). Per draw and rung: K normal instances, the connectome at median + z null_sd plus paired noise;
    the 90% interval of D is D +- 1.645 sqrt(noise^2 + (pi / 2) null_sd^2 / K) (design).
    """
    rng = np.random.default_rng(seed)
    names = list(rungs)
    counts = {r: dict.fromkeys(CLASSES, 0) for r in names}
    below = dict.fromkeys(names, 0)
    for _ in range(n):
        draws = {}
        for r in names:
            m, sd, noise = rungs[r]["median"], rungs[r]["null_sd"], rungs[r]["noise_sd"]
            null = rng.normal(m, sd, k)
            s0 = m + rng.uniform(0.0, 3.0) * sd + rng.normal(0.0, noise)
            draws[r] = (s0, null, np.sqrt(noise**2 + np.pi / 2 * sd**2 / k))
        p = holm(np.array([rank_p(s0, null) for s0, null, _ in draws.values()]))
        for j, (r, (s0, null, se)) in enumerate(draws.items()):
            d = s0 - np.median(null)
            ci = (d - 1.645 * se, d + 1.645 * se)
            counts[r][outcome_class(p[j], d, ci, delta, lower_p(s0, null))] += 1
            below[r] += s0 - i_n6 <= delta
    out = {r: {"classes": {c: v / n for c, v in counts[r].items()}, "p_dI_N6_le_delta": below[r] / n}
           for r in names}  # fmt: skip
    return {r: v | {"revise_design": v["classes"][CLASSES[4]] > 0.5} for r, v in out.items()}
