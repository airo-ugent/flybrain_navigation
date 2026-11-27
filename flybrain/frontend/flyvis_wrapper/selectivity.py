"""Direction selectivity of T4 and T5 on lattice gratings (docs/04 E1, D1 criterion a).

The DSI follows flyvis' own moving-edge analysis (``flyvis.analysis.moving_bar_responses``,
Lappalainen et al. 2024): the response per direction is the peak of the rectified voltage of the
central-column cell within the stimulus window (here after an onset skip), and
DSI = |sum_theta r_theta exp(i theta)| / sum_theta r_theta, 0 for no tuning, 1 for one direction only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

T4_T5 = ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")

# Preferred directions in the lattice frame from flyvis' ground truth (Maisak et al. 2013 tuning curves
# in flyvis.utils.groundtruth_utils: T4a/T5a 180 deg, T4b/T5b 0, T4c/T5c 90, T4d/T5d 270).
KNOWN_PREFERRED_DEG = {"a": 180.0, "b": 0.0, "c": 90.0, "d": 270.0}


def peak_responses(
    trace: np.ndarray, onset_frame: int, n_stim_frames: int, dt: float, skip_s: float = 0.5
) -> np.ndarray:
    """(..., n_frames) voltage traces -> (...) peak rectified response in the stimulus window."""
    skip = round(skip_s / dt)
    window = trace[..., onset_frame + skip : onset_frame + n_stim_frames]
    return np.clip(window, 0.0, None).max(axis=-1)


def dsi(responses: np.ndarray, directions_deg: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Vector-sum DSI and preferred direction (deg, 0 to 360) over the last axis (directions)."""
    th = np.radians(np.asarray(directions_deg, dtype=np.float64))
    r = np.asarray(responses, dtype=np.float64)
    vec = (r * np.exp(1j * th)).sum(axis=-1)
    tot = r.sum(axis=-1)
    safe = np.where(tot > 0, tot, 1.0)
    return np.where(tot > 0, np.abs(vec) / safe, 0.0), np.degrees(np.angle(vec)) % 360


def angular_distance_deg(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    d = np.abs((np.asarray(a) - np.asarray(b)) % 360)
    return np.minimum(d, 360 - d)
