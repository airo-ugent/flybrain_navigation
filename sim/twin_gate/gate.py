"""Real-against-simulated distances per statistic and the pass table (docs/04 1.10).

Arm "a" is the reference (the real recordings), arm "b" the simulated one; each arm pools its episodes
(the simulated side pools its repeated renders). Distance per statistic (KIND):

- ``ks``: two-sample Kolmogorov-Smirnov statistic on the pooled samples (unitless);
- ``ks_column``: KS per covered column, then the median over columns (docs/04: "per-column adapted-
  contrast distribution"; the aggregation over columns is not registered, the median is a stand-in);
- ``w1``: Wasserstein-1 distance, in the statistic's unit;
- ``rel``: |mean_b / mean_a - 1| (docs/04: "band power within +/-25%").

THRESHOLDS holds the values docs/04 1.10 registers for a statistic computed here (KS <= 0.1 for the
adapted contrast, +/-25% band power); every other statistic has None, to be set from the twin-gate
recordings and registered before D2. Statistics with no threshold are reported, never gating.
The rows that need the gate kit's surveyed targets (lidar range error, sonar detection by incidence
angle) are ``range_error`` and ``detection_by_angle``; the recorded episodes have no such targets.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from sim.twin_gate.stats import BANDS_HZ, SPATIAL_CPC, band_name, spatial_name

KIND = {
    "luminance": "ks",
    "contrast": "ks_column",
    "temporal_change": "ks",
    **{spatial_name(f): "rel" for f in SPATIAL_CPC},
    **{band_name(lo, hi): "rel" for lo, hi in BANDS_HZ},
    "range": "w1",
    "hit_fraction": "w1",
    "points": "w1",
    "plane_nearest": "w1",
    "reading": "w1",
    "echo_fraction": "w1",
    **{n: "w1" for n in ("v_x", "v_y", "omega", "err_v_x", "err_v_y", "err_omega")},
}
THRESHOLDS: dict[str, float | None] = dict.fromkeys(KIND) | {
    "contrast": 0.1,
    **{band_name(lo, hi): 0.25 for lo, hi in BANDS_HZ},
}
RANGE_ERROR_M = (0.03, 0.10)  # docs/04 1.10: median and 95th percentile of |range error| on targets
DETECTION_TOL = 0.2  # docs/04 1.10: sonar detection probability per 10 deg bin; also the glass return rate


def distance(kind: str, a: np.ndarray, b: np.ndarray) -> float:
    """The KIND distance between samples a (reference) and b."""
    if kind == "ks":
        return float(ks_2samp(a, b).statistic)
    if kind == "ks_column":
        return float(np.median([ks_2samp(a[:, j], b[:, j]).statistic for j in range(a.shape[1])]))
    if kind == "w1":
        return float(wasserstein_distance(a, b))
    if kind == "rel":
        return float(abs(np.mean(b) / np.mean(a) - 1.0))
    raise ValueError(kind)


def pool(sets: list[dict[str, dict[str, np.ndarray]]]) -> dict[str, dict[str, np.ndarray]]:
    """Concatenate the tables of several episodes statistic by statistic (along frames)."""
    return {s: {n: np.concatenate([t[s][n] for t in sets]) for n in sets[0][s]} for s in sets[0]}


def compare(a: dict, b: dict) -> list[dict]:
    """Pooled tables a (reference) and b -> one row per statistic: distance, threshold, verdict."""
    rows = []
    for sensor, tab in a.items():
        for name, x in tab.items():
            d = distance(KIND[name], x, b[sensor][name])
            thr = THRESHOLDS[name]
            verdict = "no threshold" if thr is None else ("pass" if d <= thr else "fail")
            rows.append(
                {
                    "sensor": sensor,
                    "statistic": name,
                    "distance": KIND[name],
                    "value": d,
                    "threshold": thr,
                    "verdict": verdict,
                }
            )
    return rows


def sensor_verdicts(rows: list[dict]) -> dict[str, str]:
    """Per sensor: fail if any statistic fails, pass if a thresholded one passes and none fails, else unset.

    A failing sensor leaves the confirmatory simulation conditions (docs/04 1.10)."""
    out: dict[str, str] = {}
    for r in rows:
        v, prev = r["verdict"], out.get(r["sensor"], "unset")
        out[r["sensor"]] = "fail" if "fail" in (v, prev) else ("pass" if "pass" in (v, prev) else "unset")
    return out


def range_error(measured: np.ndarray, surveyed: np.ndarray) -> dict[str, float | bool]:
    """Lidar range error on surveyed targets crossing the scan plane: median and 95th percentile of
    |measured - surveyed| against docs/04's 3 cm and 10 cm."""
    e = np.abs(np.asarray(measured) - np.asarray(surveyed))
    med, p95 = float(np.median(e)), float(np.percentile(e, 95))
    return {"median_m": med, "p95_m": p95, "pass": med <= RANGE_ERROR_M[0] and p95 <= RANGE_ERROR_M[1]}


def detection_by_angle(angle_deg: np.ndarray, detected: np.ndarray) -> dict[float, float]:
    """Sonar detection probability per 10 deg incidence-angle bin (bin start in deg -> share detected),
    for one target material; the gate compares arms bin by bin within DETECTION_TOL."""
    b = np.floor(np.asarray(angle_deg) / 10.0) * 10.0
    det = np.asarray(detected, dtype=float)
    return {float(k): float(det[b == k].mean()) for k in np.unique(b)}
