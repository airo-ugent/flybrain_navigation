"""DN-pool features: filtered rates and their standardisation (docs/05 section 6.1, section 6.4 "DN path").

Rates are filtered with tau_r = 50 ms of robot time, so the decay per model step dt is exp(-s dt / tau_r)
and the filter is the same in robot time for every s (docs/06 section 5, "Robot time").
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

TAU_R = 0.050  # s of robot time
SD_FLOOR = 1.0  # Hz


def filter_rates(spikes: np.ndarray, dt: float, s: float) -> np.ndarray:
    """Filtered rates (spikes per model second) of spike indicators ``spikes`` (T, N) at model step dt (s).

    Row t is r-bar(t + dt) = r-bar(t) exp(-s dt / tau_r) + s S(t) / tau_r, from r-bar = 0.
    """
    a = np.exp(-s * dt / TAU_R)
    return lfilter([s / TAU_R], [1.0, -a], np.asarray(spikes, dtype=np.float64), axis=0)


N6_DECAY = np.exp(-0.020 / TAU_R)  # N6's filter decay per 20 ms frame (openloop.states.FRAME_MS)


def n6_vector(cur: np.ndarray) -> np.ndarray:
    """N6's input (docs/04 1.6): all VPN currents (T, n_vpn) filtered with tau_r, unit gain, one step per
    20 ms frame (openloop.states.FRAME_MS)."""
    return lfilter([1 - N6_DECAY], [1, -N6_DECAY], cur.astype(np.float64), axis=0)


def n6_step(x: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """One frame of n6_vector online: the filtered currents ``x`` advanced by currents ``cur`` (float64);
    from x = 0 the steps equal n6_vector's rows bit for bit."""
    return (1 - N6_DECAY) * cur + N6_DECAY * x


def standardiser(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Training-fold mean and scale max(SD, 1 Hz) per feature."""
    return x_train.mean(axis=0), np.maximum(x_train.std(axis=0), SD_FLOOR)


def lag_pairs(
    x: np.ndarray, y: np.ndarray, blocks: np.ndarray, steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs (x(t + l), y(t)) within each scene block for a label lag of ``steps`` samples (docs/04 1.13)."""
    keep_x = np.zeros(len(blocks), bool)
    keep_y = np.zeros(len(blocks), bool)
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        if len(idx) > steps:
            keep_x[idx[steps:]] = True
            keep_y[idx[: len(idx) - steps]] = True
    return x[keep_x], y[keep_y], blocks[keep_y]
