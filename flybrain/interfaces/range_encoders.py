"""Range encoders RE0, RE1 and RE2 on a recorded episode's scans and sonar ranges (docs/05 section 3).

Each encoder turns the streams of an episode (``scan`` (T, 2, R) with ``lidar_azimuth`` and
``lidar_origin`` in base_link, ``sonar`` (T, 8), ``outline``, ``t``) into a signal table: one row per cache
frame (frame k from the sample of step k, as the front-end cache stores frame k after image k), one column
per signal. An injection set (flybrain/interfaces/injection_sets.py) maps each target neuron to a column,
and :func:`drive` gives the (T, n) input of its neurons; :func:`onto` adds RE1 currents to the cached VPN
currents. RE1 signals are currents in the cache's units (I_k / g_fe, so the pilot's g_fe scales both);
RE2 signals are Poisson rates in Hz, drawn by the engine with the episode's shared seed (docs/05 1.4).
RE0 is the identity: no signal, no targets.

RE1 (docs/05 3.2). Both scans and the sonars are taken in base_link, relative to the eye (``eye_origin``,
at (-0.002, 0) in the plane). Each scanner's hits are split along its ray order into clusters at a miss,
beyond 5 m or where neighbours lie more than 0.1 m + 0.02 d apart (merging the scanners by bearing
interleaves points that parallax puts on different surfaces); a cluster is an object at its nearest
point with half-width r = half its end-to-end chord (at least 0.05 m). Each sonar echo is an object on
its axis with r = 0.25 m. Objects are tracked by a constant-velocity Kalman filter in base_link (lidar
clusters assigned to tracks by minimum total distance within a gate, each sonar a track of its own),
giving d, phi and d_dot; then theta = 2 atan(r / d), theta_dot = -2 s r d_dot / (d^2 + r^2), and objects
beyond 5 m or below 2 deg are dropped. Per eye, size = g_theta max_j a_j G(theta_j) and speed =
g_theta_dot max_j a_j [theta_dot_j]_+ / theta_dot_ref, with a_j the share of the eye's valid columns
(673 of 721 on the map) inside the disc of diameter theta_j at (phi_j, 0). Receptive field [stand-in]:
the neuron's whole eye, since the input map's column assignment and receptive-field bins are
placeholders (VPN currents are pooled per eye too). The E6-encoders run is scripts/run_e6_encoders.py.

RE2 (docs/05 3.3). Per sector q (45 deg, centred on q x 45 deg) and sensor, d_q is the smallest clearance
to the footprint rectangle of the lidar points in the sector, or of sonar q's echo point; p_q =
clip((3.0 - d_q) / (3.0 - 0.2), 0, 1) and the rate is 200 p_q Hz [stand-in reading: clearance from the
footprint, not the raw range, so the scanners at the corners and the sonars on the bumpers agree].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

EYE_XY = np.array([-0.002, 0.0])  # eye_origin in base_link (docs/05 1.1)
SPLIT_M, SPLIT_PER_M = 0.1, 0.02
R_MIN_M, R_SONAR_M = 0.05, 0.25
D_MAX_M, THETA_MIN = 5.0, math.radians(2.0)
G_PEAK, G_SD = math.radians(60.0), math.radians(30.0)  # [stand-in; verify: Ache et al. 2019]
THETA_DOT_REF = 1.0  # rad/s [stand-in]
P_NEAR_M, P_FAR_M, RATE_MAX_HZ = 0.2, 3.0, 200.0
N_SECTORS = 8
# sonar positions and headings in base_link, sector order S0..S7 (the base URDF, as the twin's
# sim/sensors/range.py; the streams record the sonar ranges in this order)
SONAR_XY = np.array([[0.3299, 0.0], [0.304, 0.2565], [0.0, 0.2825], [-0.304, 0.2565], [-0.3299, 0.0],
                     [-0.304, -0.2565], [0.0, -0.2825], [0.304, -0.2565]])  # fmt: skip
SONAR_HEADING = np.radians(np.arange(N_SECTORS) * 45.0)
ACCEL_SD, MEAS_SD, VEL_SD0 = 2.0, 0.03, 1.0  # Kalman filter: m/s^2, m, m/s [design]
GATE_M, MAX_MISSES = 0.15, 3  # 0.15 m per frame: about 4x the fastest plausible relative speed
EYES = ("R", "L")  # order of the eyes in the input map's column directions


def clusters(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One scanner's eye-relative hits (R, 2) in ray order (NaN for a miss) -> objects: nearest points
    (k, 2) and half-widths (k,). A cluster ends at a miss, beyond 5 m or at a jump between neighbours."""
    d = np.hypot(*points.T)
    ok = d <= D_MAX_M  # False for NaN
    jump = np.hypot(*np.diff(points, axis=0).T) > SPLIT_M + SPLIT_PER_M * np.fmin(d[1:], d[:-1])
    label = np.cumsum(np.r_[0, ~ok[:-1] | ~ok[1:] | jump])[ok]
    cut = np.flatnonzero(np.diff(label)) + 1
    near, half = [], []
    for c, dc in zip(np.split(points[ok], cut), np.split(d[ok], cut), strict=True):
        if len(c):
            near.append(c[np.argmin(dc)])
            half.append(max(R_MIN_M, 0.5 * float(np.hypot(*(c[-1] - c[0])))))
    return np.array(near).reshape(-1, 2), np.array(half)


@dataclass
class Track:
    """Constant-velocity Kalman state (x, y, vx, vy) of one object in base_link (eye-relative)."""

    x: np.ndarray
    P: np.ndarray = field(default_factory=lambda: np.diag([MEAS_SD**2] * 2 + [VEL_SD0**2] * 2))
    r: float = R_MIN_M
    misses: int = 0

    def predict(self, dt: float) -> None:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        g = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + ACCEL_SD**2 * g @ g.T

    def update(self, z: np.ndarray, r: float) -> None:
        S = self.P[:2, :2] + MEAS_SD**2 * np.eye(2)
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.x[:2])
        self.P = (np.eye(4) - K[:, :2] @ np.eye(2, 4)) @ self.P
        self.r, self.misses = r, 0


def step(tracks: list[Track], z: np.ndarray, r: np.ndarray, dt: float) -> list[Track]:
    """Predict, assign measurements (z, r) within GATE_M at least total distance, update, spawn, prune."""
    for t in tracks:
        t.predict(dt)
        t.misses += 1
    used = set()
    if tracks and len(z):
        cost = np.hypot(*(np.array([t.x[:2] for t in tracks])[:, None] - z[None]).transpose(2, 0, 1))
        rows, cols = linear_sum_assignment(np.where(cost < GATE_M, cost, 1e6))
        ok = cost[rows, cols] < GATE_M
        for i, j in zip(rows[ok], cols[ok], strict=True):
            tracks[i].update(z[j], float(r[j]))
        used = set(cols[ok].tolist())
    tracks += [Track(np.r_[z[j], 0.0, 0.0], r=float(r[j])) for j in range(len(z)) if j not in used]
    return [t for t in tracks if t.misses <= MAX_MISSES]


def lidar_points(scan: np.ndarray, azimuth: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """(S, R, 2) eye-relative hits of one step's scans (ranges and azimuths (S, R), origins (S, 2)), in
    ray order, NaN for a miss."""
    r = np.where(np.isfinite(scan), scan, np.nan)
    return origin[:, None] + r[..., None] * np.stack([np.cos(azimuth), np.sin(azimuth)], -1) - EYE_XY


def sonar_points(sonar: np.ndarray) -> np.ndarray:
    """(8, 2) eye-relative echo points of one step's sonar ranges (NaN where there is no echo)."""
    u = np.stack([np.cos(SONAR_HEADING), np.sin(SONAR_HEADING)], -1)
    p = SONAR_XY + np.where(np.isfinite(sonar), sonar, np.nan)[:, None] * u
    return p - EYE_XY


def objects(z: dict) -> list[np.ndarray]:
    """Per step the tracked objects updated in it, (k, 4): d, phi, r, d_dot (eye-relative, base_link)."""
    dt = float(z["t"][1] - z["t"][0])
    lidar: list[Track] = []
    sonar: list[list[Track]] = [[] for _ in range(N_SECTORS)]
    out = []
    for k in range(len(z["t"])):
        found = [clusters(p) for p in lidar_points(z["scan"][k], z["lidar_azimuth"], z["lidar_origin"])]
        near, half = np.concatenate([n for n, _ in found]), np.concatenate([h for _, h in found])
        lidar = step(lidar, near, half, dt)
        sp = sonar_points(z["sonar"][k])
        for q in range(N_SECTORS):
            hit = np.isfinite(sp[q]).all() and np.hypot(*sp[q]) <= D_MAX_M
            sonar[q] = step(sonar[q], sp[q][None] if hit else np.zeros((0, 2)), np.array([R_SONAR_M]), dt)
        seen = [t for t in lidar + [t for ts in sonar for t in ts] if t.misses == 0]
        live, r = np.array([t.x for t in seen]).reshape(-1, 4), np.array([t.r for t in seen])
        d = np.hypot(*live[:, :2].T)
        d_dot = np.einsum("ij,ij->i", live[:, :2], live[:, 2:]) / np.maximum(d, 1e-9)
        out.append(np.stack([d, np.arctan2(live[:, 1], live[:, 0]), r, d_dot], -1))
    return out


def looming(obj: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """theta, theta_dot and phi of the objects (k, 4) that count: within 5 m and at least 2 deg."""
    d, phi, r, d_dot = obj.T
    theta = 2 * np.arctan2(r, d)
    theta_dot = -2 * s * r * d_dot / (d**2 + r**2)
    keep = (d <= D_MAX_M) & (theta >= THETA_MIN)
    return theta[keep], theta_dot[keep], phi[keep]


def coverage(dirs: np.ndarray, valid: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """(n_eyes, k) share of each eye's valid columns (dirs (n_eyes, n_cols, 3), unit where ``valid``)
    inside the discs of diameter theta centred at (phi, 0)."""
    u = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)])
    inside = (dirs @ u >= np.cos(theta / 2)) & valid[..., None]
    return inside.sum(axis=1) / valid.sum(axis=1)[:, None]


def re1(
    obj: list[np.ndarray], dirs: np.ndarray, valid: np.ndarray, gains: dict[str, float], s: float = 1.0
) -> pd.DataFrame:
    """RE1 signals per step: ``size/<eye>`` and ``speed/<eye>`` currents (``gains``: size, speed); ``s`` is
    the time-scaling factor (docs/05 1.2)."""
    rows = np.zeros((len(obj), 2, len(dirs)))
    for k, o in enumerate(obj):
        theta, theta_dot, phi = looming(o, s)
        if len(theta):
            a = coverage(dirs, valid, theta, phi)
            rows[k, 0] = (a * np.exp(-0.5 * ((theta - G_PEAK) / G_SD) ** 2)).max(axis=1)
            rows[k, 1] = (a * np.maximum(theta_dot, 0.0) / THETA_DOT_REF).max(axis=1)
    cols = {
        f"{c}/{e}": gains[c] * rows[:, i, j]
        for i, c in enumerate(("size", "speed"))
        for j, e in enumerate(EYES)
    }
    return pd.DataFrame(cols)


def clearance(points: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Distance of base_link points (N, 2) to the footprint rectangle of half-extents ``half``."""
    return np.hypot(*np.maximum(np.abs(points) - half, 0.0).T)


def sector(points: np.ndarray) -> np.ndarray:
    """Sector index 0..7 of base_link points by bearing (sector q centred on q x 45 deg)."""
    return np.round(np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi / N_SECTORS)).astype(int) % N_SECTORS


def re2(z: dict) -> pd.DataFrame:
    """RE2 rates (Hz) per step: ``S<q>/lidar`` and ``S<q>/sonar``."""
    half = np.abs(z["outline"]).max(axis=0)
    n = len(z["t"])
    d = np.full((n, 2, N_SECTORS), np.inf)
    for k in range(n):
        p = lidar_points(z["scan"][k], z["lidar_azimuth"], z["lidar_origin"]).reshape(-1, 2) + EYE_XY
        p = p[np.isfinite(p).all(1)]
        np.minimum.at(d[k, 0], sector(p), clearance(p, half))
        sp = sonar_points(z["sonar"][k]) + EYE_XY
        ok = np.isfinite(sp).all(1)
        d[k, 1, ok] = clearance(sp[ok], half)
    rate = RATE_MAX_HZ * np.clip((P_FAR_M - d) / (P_FAR_M - P_NEAR_M), 0.0, 1.0)
    return pd.DataFrame(
        {f"S{q}/{s}": rate[:, i, q] for q in range(N_SECTORS) for i, s in enumerate(("lidar", "sonar"))}
    )


def re0(z: dict) -> pd.DataFrame:
    """RE0: no range signal (an empty table with one row per step)."""
    return pd.DataFrame(index=range(len(z["t"])))


def drive(signals: pd.DataFrame, injection: pd.DataFrame) -> np.ndarray:
    """(T, n) input of the injection set's neurons (its row order) from the signal table."""
    return signals[list(injection["signal"])].to_numpy(np.float32)


def onto(currents: np.ndarray, vpn_ids: np.ndarray, x: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Cached VPN currents (T, n_vpn) plus an encoder's currents x (T, n) on neurons ``ids`` (VPNs)."""
    col = np.searchsorted(vpn_ids, ids)
    if len(ids) and not np.array_equal(vpn_ids[np.minimum(col, len(vpn_ids) - 1)], ids):
        raise ValueError("encoder targets outside the VPN currents")
    out = np.array(currents, dtype=np.float32)
    np.add.at(out, (slice(None), col), x)
    return out
