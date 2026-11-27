"""Engine parity metrics for the docs/04 E1 table (dt parity and Brian2 agreement).

Pass criterion (design): rate correlation r >= 0.95, and at least 90% of active neurons within
``max(2 Hz, 0.2 x reference rate)`` of the reference.

Choices made here, open for the PI (not fixed by docs/04): rates are trial means per neuron; a neuron is
"active" if either engine fires at ``ACTIVE_HZ`` or more (union, so a neuron silenced by one engine
counts against it); r is Pearson's correlation over the active neurons (the all-neuron r is reported too).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# docs/04 E1 parity thresholds (the single copy; flybrain.viz.figures draws its band from these)
ACTIVE_HZ = 1.0  # a neuron is active if either engine fires at this rate or more
ABS_TOL_HZ = 2.0  # tolerance floor, Hz
REL_TOL = 0.2  # tolerance as a fraction of the reference rate
R_MIN = 0.95  # minimum rate correlation over active neurons
FRAC_MIN = 0.90  # minimum fraction of active neurons within tolerance


@dataclass(frozen=True)
class RateParity:
    r_active: float
    r_all: float
    n_active: int
    n_within: int
    frac_within: float
    mean_ref_hz: float
    mean_test_hz: float

    @property
    def passed(self) -> bool:
        return self.n_active > 1 and self.r_active >= R_MIN and self.frac_within >= FRAC_MIN

    def summary(self) -> str:
        return (
            f"r={self.r_active:.4f} (all {self.r_all:.4f}), within={self.n_within}/{self.n_active}"
            f" ({100 * self.frac_within:.1f}%), mean {self.mean_ref_hz:.2f} vs {self.mean_test_hz:.2f} Hz,"
            f" {'PASS' if self.passed else 'FAIL'}"
        )


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def rate_parity(ref_hz: np.ndarray, test_hz: np.ndarray) -> RateParity:
    """Compare per-neuron rates; 2-D inputs (trial, neuron) are averaged over trials first."""
    ref = np.asarray(ref_hz, dtype=np.float64)
    test = np.asarray(test_hz, dtype=np.float64)
    if ref.ndim == 2:
        ref = ref.mean(axis=0)
    if test.ndim == 2:
        test = test.mean(axis=0)
    if ref.shape != test.shape or ref.ndim != 1:
        raise ValueError("rates must have matching shape (n,) or (trials, n)")
    active = (ref >= ACTIVE_HZ) | (test >= ACTIVE_HZ)
    tol = np.maximum(ABS_TOL_HZ, REL_TOL * ref)
    within = np.abs(test - ref) <= tol
    n_active = int(active.sum())
    n_within = int((within & active).sum())
    return RateParity(
        r_active=_pearson(ref[active], test[active]),
        r_all=_pearson(ref, test),
        n_active=n_active,
        n_within=n_within,
        frac_within=n_within / n_active if n_active else float("nan"),
        mean_ref_hz=float(ref.mean()),
        mean_test_hz=float(test.mean()),
    )
