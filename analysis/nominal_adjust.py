"""Nominal adjustment, the one rule of docs/04 E3 step 3 (docs/06 section 6), and the ego-corrected
statistic of E3 step 2.

Inside the rung's 5th to 95th nominal percentile, each member of the connectome-plus-rung set gets a
leave-one-out Deming residual of I_deg on I_nom (vertical distance to the line fitted on the others);
the connectome's residual is then ranked among the instances' (analysis.rank_test). A quadratic
least-squares fit is the sensitivity. Outside the band the nominal-matched test (nominal_matched.py,
not written yet) decides.
"""

from __future__ import annotations

import numpy as np

from analysis.rank_test import effect, rank_p

BAND = (5.0, 95.0)


def ego_corrected(i: np.ndarray, i_ego: np.ndarray) -> float:
    """I_deg or I_nom: mean over the entering conditions of I - I_ego."""
    return float(np.mean(np.asarray(i) - np.asarray(i_ego)))


def error_ratio(var_deg: float, rel_deg: float, var_nom: float, rel_nom: float) -> float:
    """Deming error-variance ratio (I_deg error over I_nom error) from test-retest reliabilities."""
    return (1.0 - rel_deg) * var_deg / ((1.0 - rel_nom) * var_nom)


def deming(x: np.ndarray, y: np.ndarray, ratio: float) -> tuple[float, float]:
    """Deming intercept and slope of y on x, ratio = var(error in y) / var(error in x)."""
    sxx, syy = np.var(x), np.var(y)
    sxy = np.mean((x - x.mean()) * (y - y.mean()))
    d = syy - ratio * sxx
    slope = (d + np.sqrt(d * d + 4.0 * ratio * sxy * sxy)) / (2.0 * sxy)
    return float(y.mean() - slope * x.mean()), float(slope)


def in_band(i0_nom: float, null_nom: np.ndarray) -> bool:
    """True if the connectome's I_nom lies within the rung's 5th to 95th nominal percentile."""
    lo, hi = np.percentile(np.asarray(null_nom, dtype=np.float64), BAND)
    return bool(lo <= i0_nom <= hi)


def loo_residuals(x: np.ndarray, y: np.ndarray, ratio: float) -> np.ndarray:
    """Leave-one-out Deming residuals y_i - (a + b x_i), the line fitted without point i."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    out = np.empty(len(x))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        a, b = deming(x[keep], y[keep], ratio)
        out[i] = y[i] - a - b * x[i]
    return out


def loo_quadratic_residuals(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sensitivity: leave-one-out residuals of a quadratic least-squares fit of y on x."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    out = np.empty(len(x))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        out[i] = y[i] - np.polyval(np.polyfit(x[keep], y[keep], 2), x[i])
    return out


def adjust(i0_nom: float, i0_deg: float, null_nom, null_deg, ratio: float, midrank: bool = False) -> dict:
    """The one rule: in band, the connectome's LOO Deming residual ranked among the instances'.

    Always returns the nominal percentile; p and the residuals only in band (else p is None).
    """
    out = {"in_band": in_band(i0_nom, null_nom), "nominal_percentile": effect(i0_nom, null_nom)["percentile"]}
    if not out["in_band"]:
        return {**out, "p": None}
    res = loo_residuals(np.r_[i0_nom, null_nom], np.r_[i0_deg, null_deg], ratio)
    return {**out, "residuals": res, "p": rank_p(res[0], res[1:], midrank)}
