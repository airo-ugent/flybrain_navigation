"""Descriptors of DN-pool state matrices (rows = samples, columns = DNs): kernel and generalisation rank
[@legenstein2007edge], participation ratio, echo state [@manjunath2013echo] and a conditional Lyapunov
exponent [verify: Verstraeten and Schrauwen 2009, not in references.bib]."""

from __future__ import annotations

import numpy as np

from flybrain.core.regime_check import ECHO_SD_FLOOR_HZ, ECHO_TOL


def singular_values(x: np.ndarray) -> np.ndarray:
    """Singular values of the column-centred x, largest first."""
    return np.linalg.svd(x - x.mean(0), compute_uv=False)


def ranks(kernel: np.ndarray, general: np.ndarray, tol: float) -> tuple[int, int]:
    """Kernel and generalisation rank: singular values of each state matrix (rows = trials) above one
    threshold, tol x the largest singular value of the kernel matrix."""
    sk, sg = singular_values(kernel), singular_values(general)
    return int((sk > tol * sk[0]).sum()), int((sg > tol * sk[0]).sum())


def spectrum_contrast(kernel: np.ndarray, general: np.ndarray) -> float:
    """Threshold-free contrast of the two rank matrices: sum over ordered singular values of (s_kernel -
    s_general) over sum s_kernel; 0 when noise around one template spreads the states as far as distinct
    inputs do, 1 when it does not spread them at all."""
    sk, sg = singular_values(kernel), singular_values(general)
    return float((sk - sg).sum() / sk.sum())


def participation_ratio(x: np.ndarray) -> float:
    """(sum lambda)^2 / sum lambda^2 over the eigenvalues lambda of the covariance of x."""
    lam = singular_values(x) ** 2
    return float(lam.sum() ** 2 / (lam**2).sum())


def z_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """RMS over DNs of the difference of two runs' rates, z-scored per DN over both (SD floored at 1 Hz)."""
    both = np.concatenate([a, b])
    sd = np.maximum(both.std(0), ECHO_SD_FLOOR_HZ)
    return np.sqrt((((a - b) / sd) ** 2).mean(1))


def echo_state(a: np.ndarray, b: np.ndarray, sample_ms: float, window_ms: float) -> dict:
    """docs/04 1.9 item 4 on two runs from different initial states under the same input: passes if their
    z-distance falls below 5% of the SD within ``window_ms`` and stays there to the end."""
    d = z_distance(a, b)
    above = np.flatnonzero(d >= ECHO_TOL)
    settle = 0.0 if above.size == 0 else float((above[-1] + 1) * sample_ms)
    converged = above.size == 0 or above[-1] + 1 < len(d)
    return {
        "settle_ms": settle if converged else None,
        "passes": bool(converged and settle <= window_ms),
        "distance_final": float(d[-1]),
        "distance_median_last_half": float(np.median(d[len(d) // 2 :])),
    }


def lyapunov_exponent(d: np.ndarray, sample_ms: float, window_ms: float) -> float:
    """Growth rate (1/s) of the log distance between a run and its perturbed copy: least-squares slope of
    ln d over ``window_ms`` from the first sample where d > 0 (samples with d = 0 skipped); NaN if fewer
    than two samples remain."""
    pos = np.flatnonzero(d > 0)
    if pos.size == 0:
        return float("nan")
    i = pos[pos <= pos[0] + window_ms / sample_ms]
    if i.size < 2:
        return float("nan")
    return float(np.polyfit(i * sample_ms / 1000.0, np.log(d[i]), 1)[0])
