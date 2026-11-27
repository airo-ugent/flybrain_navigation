"""Per-sensor statistics of one recorded episode (docs/04 1.10; docs/06 2.1); plain numpy.

Each function returns a table of samples, {statistic: array}: 1-D samples, except the camera's
``contrast`` (frames x covered columns) for the per-column test of docs/04 1.10. An episode directory has
the twin's format (cam_C01..C04.npz, streams.npz, manifest.yaml); real recordings are converted to it
[design]. Camera statistics use the eye sampler's columns in both arms (88 deg cut, body mask in W).

Stand-ins [design, unregistered]: the temporal bands, the spatial frequencies and the scan's nearest-hit
statistic; luminance is the cache's (sRGB decode, Rec. 709 weights for Rh1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.signal

from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY
from flybrain.openloop.cache import adapt, episode_files, sample_episode
from sim.sensors.range import LIDARS
from sim.tasks.log_episode import odometry_twist

BANDS_HZ = ((0.1, 1.0), (1.0, 5.0), (5.0, 25.0))  # (lo, hi] of the temporal power spectrum [design]
SPATIAL_CPC = (1 / 16, 1 / 8, 1 / 4, 1 / 2)  # cycles per column spacing on the hex lattice [design]
N_ORIENT = 6  # orientations averaged per spatial frequency
WELCH_SEG = 256  # frames per Welch segment (5.1 s at 50 Hz)


def band_name(lo: float, hi: float) -> str:
    return f"band_power_{lo:g}-{hi:g}Hz"


def spatial_name(f: float) -> str:
    return f"spatial_power_{f:g}cpc"


def spatial_power(contrast: np.ndarray, covered: np.ndarray) -> dict[str, np.ndarray]:
    """Power of the covered columns' contrast at each SPATIAL_CPC, averaged over N_ORIENT orientations.

    Non-uniform DFT on the lattice positions (column spacing 1) of each eye, frame mean removed;
    samples are frames x eyes.
    """
    th = np.pi * np.arange(N_ORIENT) / N_ORIENT
    k = 2 * np.pi * np.array([[f * np.cos(t), f * np.sin(t)] for f in SPATIAL_CPC for t in th])  # (F*O, 2)
    out = []
    for e in range(covered.shape[0]):
        x = contrast[:, e, covered[e]]
        x = x - x.mean(1, keepdims=True)
        basis = np.exp(-1j * LATTICE.xy[covered[e]] @ k.T)
        p = np.abs(x @ basis) ** 2 / x.shape[1]
        out.append(p.reshape(len(x), len(SPATIAL_CPC), N_ORIENT).mean(2))
    p = np.concatenate(out)
    return {spatial_name(f): p[:, j] for j, f in enumerate(SPATIAL_CPC)}


def band_power(contrast: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """Per-column power of the contrast in each of BANDS_HZ (Welch); samples are columns."""
    f, p = scipy.signal.welch(contrast, fs=1 / dt, axis=0, nperseg=min(WELCH_SEG, len(contrast)))
    df = f[1] - f[0]
    return {band_name(lo, hi): p[(f > lo) & (f <= hi)].sum(0) * df for lo, hi in BANDS_HZ}


def camera_stats(cols: np.ndarray, covered: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """Columns (T, 2, 721) of linear luminance from the eye sampler; ``covered`` (2, 721) of its W."""
    contrast = adapt(cols, covered, dt) / GREY - 1.0  # docs/05 2.4 adaptation, as contrast
    c = contrast[:, covered]
    return {
        "luminance": cols[:, covered].ravel(),
        "contrast": c,
        "temporal_change": np.abs(np.diff(c, axis=0)).ravel(),
        **spatial_power(contrast, covered),
        **band_power(c, dt),
    }


def scanner_stats(scan: np.ndarray, azimuth: np.ndarray, origin: np.ndarray) -> dict[str, np.ndarray]:
    """Scans (T, 2, rays) in m (inf: no return), base_link azimuth (2, rays), scanner xy (2, 2).

    ``plane_nearest``: per step, the nearest return of either scanner from base_link's origin in the
    scan plane (0.197 m on the twin, docs/05 3).
    """
    ok = np.isfinite(scan)
    r = np.where(ok, scan, 0.0)
    x = origin[None, :, 0, None] + r * np.cos(azimuth)
    y = origin[None, :, 1, None] + r * np.sin(azimuth)
    return {
        "range": scan[ok],
        "hit_fraction": ok.mean(-1).ravel(),
        "points": ok.sum(-1).ravel().astype(float),
        "plane_nearest": np.where(ok, np.hypot(x, y), np.inf).min(axis=(1, 2)),
    }


def sonar_stats(sonar: np.ndarray) -> dict[str, np.ndarray]:
    """Readings (T, 8) in m (inf: no echo): finite readings; per step, the fraction of sonars with an echo."""
    ok = np.isfinite(sonar)
    return {"reading": sonar[ok], "echo_fraction": ok.mean(1)}


def twist_stats(pose: np.ndarray, cmd: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """Odometry twist (forward difference of the planar pose) and its residual from the applied command."""
    tw = odometry_twist(pose, dt)
    out = {}
    for j, n in enumerate(("v_x", "v_y", "omega")):
        out[n] = tw[:, j]
        out[f"err_{n}"] = tw[:, j] - cmd[:, j]
    return out


def episode_stats(episode: Path, sampler) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    """{sensor: table} of one episode and its file hashes (checked against the episode manifest)."""
    episode = Path(episode)
    files = episode_files(episode)
    z = np.load(episode / "streams.npz", allow_pickle=False)
    dt = float(z["t"][1] - z["t"][0])
    origin = z["lidar_origin"] if "lidar_origin" in z.files else np.array([p[:2] for p, _ in LIDARS.values()])
    cmd = z["cmd_applied"] if "cmd_applied" in z.files else z["cmd"]  # first episode: no delay, no stream
    tables = {
        "camera": camera_stats(sample_episode(episode, sampler), sampler.covered, dt),
        "scanner": scanner_stats(z["scan"], z["lidar_azimuth"], origin),
        "sonar": sonar_stats(z["sonar"]),
        "odometry": twist_stats(z["odom_pose"], cmd, dt),
    }
    return tables, files


def summary(tables: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    """One row per statistic: n, mean, 5th, 50th and 95th percentile."""
    rows = []
    for sensor, tab in tables.items():
        for name, x in tab.items():
            x = np.asarray(x, dtype=np.float64).ravel()
            p5, p50, p95 = np.percentile(x, (5, 50, 95)) if len(x) else (np.nan,) * 3
            rows.append(
                {
                    "sensor": sensor,
                    "statistic": name,
                    "n": len(x),
                    "mean": float(np.mean(x)) if len(x) else np.nan,
                    "p5": float(p5),
                    "p50": float(p50),
                    "p95": float(p95),
                }
            )
    return rows
