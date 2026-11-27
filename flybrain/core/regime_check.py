"""The D1 regime check over the gain-drive grid (docs/04 E1 item 4), with two descriptors.

A grid point passes if at least 80% of superclasses have their mean rate in the band and under
``REGIME_MAX_FRAC_ABOVE`` of neurons fire above 100 Hz (2% since PI decision 20, the docs/04 design value
1%); a network passes if some grid point does. The band is an input from the config: PI decision 20 set
0.5 to 10 Hz (the docs/04 section 1.3 design value 0.5 to 5 Hz stays in the earlier configs). The raw spectral
radius is a descriptor only (docs/04 section 1.3). The echo-state check is the docs/04 section 1.9
item 4 rule in its simplest form: two runs from different initial states under the same drive (the same
Poisson events under a Poisson drive).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.signal import lfilter

from flybrain.core.criteria import REGIME_MAX_FRAC_ABOVE, REGIME_MIN_FRAC_IN_BAND, REGIME_RATE_HZ
from flybrain.core.operating_point import driven_engine

ECHO_TOL = 0.05  # RMS difference of z-scored DN rates, in units of their SD (docs/04 1.9 item 4)
ECHO_SD_FLOOR_HZ = 1.0  # standardisation by max(SD, 1 Hz) (docs/04 1.3)
ECHO_TAU_MS = 50.0  # DN rate filter tau_r (docs/04 1.3)


def superclass_rates(rates_hz: np.ndarray, superclass: pd.Series) -> pd.DataFrame:
    """Mean rate and neuron count per superclass (columns ``mean``, ``n``), highest mean first."""
    df = pd.DataFrame({"r": rates_hz, "sc": superclass.fillna("unknown").to_numpy()})
    out = df.groupby("sc")["r"].agg(mean="mean", n="size")
    return out.sort_values("mean", ascending=False)


def point_summary(rates_hz: np.ndarray, superclass: pd.Series, band: tuple[float, float]) -> dict:
    """In-band share of superclasses, share of neurons above 100 Hz and the docs/04 verdict.

    ``frac_in_band_folded`` is a second reading with each ``*_tbc`` superclass merged into its parent.
    """
    lo, hi = band

    def share(sc: pd.Series) -> tuple[int, int]:
        m = superclass_rates(rates_hz, sc)["mean"]
        return int(((m >= lo) & (m <= hi)).sum()), len(m)

    n_in, n_groups = share(superclass)
    n_in_f, n_groups_f = share(superclass.str.removesuffix("_tbc"))
    frac_above = float((rates_hz > REGIME_RATE_HZ).mean())
    frac_in = n_in / n_groups
    return {
        "n_in_band": n_in,
        "n_superclasses": n_groups,
        "frac_in_band": frac_in,
        "frac_in_band_folded": n_in_f / n_groups_f,
        "frac_above_100hz": frac_above,
        "mean_rate_hz": float(rates_hz.mean()),
        "frac_silent": float((rates_hz == 0).mean()),
        "passes": bool(frac_in >= REGIME_MIN_FRAC_IN_BAND and frac_above < REGIME_MAX_FRAC_ABOVE),
    }


def best_point(points: list[dict]) -> dict:
    """The point with the most superclasses in band among those under the bar above 100 Hz (all if none is);
    ties go to the lower gain, then the lower drive (docs/04 1.3)."""
    calm = [p for p in points if p["frac_above_100hz"] < REGIME_MAX_FRAC_ABOVE] or points
    return min(calm, key=lambda p: (-p["frac_in_band"], p["gain_mv"], p["drive"]))


def spectral_radius(w: sp.csr_matrix, n_iter: int = 400, seed: int = 0) -> float:
    """Raw spectral radius of ``w`` by power iteration (descriptor only).

    The radius is the mean growth rate of ``|w^k x|`` over the second half of the iterations, which
    converges also when the leading eigenvalues are a complex pair.
    """
    wt = w.T.tocsr()  # x @ w as wt @ x; the spectrum is the same
    x = np.random.default_rng(seed).standard_normal(w.shape[0])
    x /= np.linalg.norm(x)
    logs = []
    for _ in range(n_iter):
        x = wt @ x
        nrm = np.linalg.norm(x)
        if nrm == 0:
            return 0.0
        logs.append(np.log(nrm))
        x /= nrm
    return float(np.exp(np.mean(logs[n_iter // 2 :])))


def dn_rate_traces(eng, dn_index: np.ndarray, n_steps: int) -> np.ndarray:
    """Filtered DN rates (Hz), shape (batch, steps, n_dn), from the engine's recorded spikes."""
    ev = eng.spike_events()
    col = np.full(eng.n_neurons, -1)
    col[dn_index] = np.arange(dn_index.size)
    keep = col[ev.neuron] >= 0
    step = ev.step[keep] - (eng.step_count - n_steps)  # the last n_steps steps
    spikes = np.zeros((eng.batch, n_steps, dn_index.size))
    np.add.at(spikes, (ev.trial[keep], step, col[ev.neuron[keep]]), 1.0)
    a = np.exp(-eng.dt_ms / ECHO_TAU_MS)
    return lfilter([1000.0 / ECHO_TAU_MS], [1.0, -a], spikes, axis=1)


def echo_state(
    w: sp.csr_matrix,
    gain_mv: float,
    value: float,
    dn_index: np.ndarray,
    *,
    dt_ms: float,
    run_ms: float,
    window_ms: float,
    drive: str = "constant",
    targets: np.ndarray | None = None,
    seed: int = 0,
) -> dict:
    """Two runs from different initial states under the same ``drive`` at ``value`` into ``targets``
    (docs/04 1.9 item 4, simplest form).

    DN rates are filtered with tau_r and z-scored per DN over both runs (SD floored at 1 Hz); the check
    passes if their RMS difference falls below 5% of the SD within ``window_ms`` and stays there to
    ``run_ms``.
    """
    n_steps = round(run_ms / dt_ms)
    targets = np.ones(w.shape[0], dtype=bool) if targets is None else targets
    eng = driven_engine(w, gain_mv, drive, value, targets, dt_ms=dt_ms, n_steps=n_steps, batch=2, seed=seed)
    eng.step(n_steps)
    r = dn_rate_traces(eng, dn_index, n_steps)
    mu = r.mean(axis=(0, 1))
    sd = np.maximum(r.std(axis=(0, 1)), ECHO_SD_FLOOR_HZ)
    z = (r - mu) / sd
    rms = np.sqrt(((z[0] - z[1]) ** 2).mean(axis=1))
    above = np.flatnonzero(rms >= ECHO_TOL)
    settle_ms = 0.0 if above.size == 0 else float((above[-1] + 1) * dt_ms)
    converged = settle_ms < run_ms
    return {
        "settle_ms": settle_ms if converged else None,
        "passes": bool(converged and settle_ms <= window_ms),
        "rms_final": float(rms[-1]),
        "rms_median_last_half": float(np.median(rms[n_steps // 2 :])),
        "dn_rate_hz": float(r.mean()),
        "rms": rms,
    }
