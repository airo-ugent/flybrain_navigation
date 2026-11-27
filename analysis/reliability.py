"""The D2 reliability rule for replay length, split-half reliability, and the minimum target variance
(docs/04 section 1.2 "Reliability rule" and E3 "Pilot (D2)"; docs/06 section 6, equivalence.py).

Each paired connectome-minus-instance difference is measured on two disjoint sets of test blocks; the
noise SD of the whole set follows from the halves (analysis.directional.split_half_noise_sd). Replay is
lengthened until that SD is below 25% of max(the rung's null SD, Delta), noise scaling as
1 / sqrt(replay), up to three times the planned replay. The closed-loop episode count is
analysis.directional.episode_count.
"""

from __future__ import annotations

import numpy as np

from analysis.directional import NOISE_SHARE

REPLAY_CAP = 3.0  # times the planned replay
MIN_TARGET_SHARE = 0.2  # Var(e_perp) / Var(y) within 1.5 m of an obstacle or agent


def replay_length(noise_sd: float, measured_s: float, null_sd: float, delta: float,
                  planned_s: float) -> tuple[float, bool]:  # fmt: skip
    """(replay in s, at the cap): noise_sd measured on measured_s of replay."""
    need = measured_s * (noise_sd / (NOISE_SHARE * max(null_sd, delta))) ** 2
    return float(min(max(planned_s, need), REPLAY_CAP * planned_s)), bool(need > REPLAY_CAP * planned_s)


def split_half_reliability(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman-Brown reliability of the whole set from one statistic per instance on two halves."""
    r = np.corrcoef(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))[0, 1]
    return float(2.0 * r / (1.0 + r))


def target_variance(share) -> dict:
    """Var(e_perp) / Var(y) near obstacles or agents, per output, against the 20% minimum."""
    share = np.asarray(share, dtype=np.float64)
    return {
        "share": share.tolist(),
        "minimum": MIN_TARGET_SHARE,
        "passes": bool(np.all(share >= MIN_TARGET_SHARE)),
    }
