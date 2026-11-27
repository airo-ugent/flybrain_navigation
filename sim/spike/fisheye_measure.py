"""Fisheye render measurements (numpy and scipy only, no Isaac Sim): field limit and marker projection.

Used by s2_fisheye_field.py on rendered frames and by sim/tests on synthetic ones.
"""

from __future__ import annotations

import math

import numpy as np

from sim.twin_import.camera_model import FisheyeModel

N_BINS = 72  # azimuth bins of 5 deg
PROBE_DEG = 95.0  # a bin is usable when the circle at this angle lies inside the frame


def usable_bins(model: FisheyeModel) -> np.ndarray:
    """Azimuth bins (image plane, x right, y down) whose probe circle lies inside the frame."""
    centres = -math.pi + (np.arange(N_BINS) + 0.5) * 2 * math.pi / N_BINS
    r = float(model.theta_d(math.radians(PROBE_DEG)))
    half_w = min(model.cx, model.width - 1 - model.cx)
    half_h = min(model.cy, model.height - 1 - model.cy)
    ok = (np.abs(model.fx * r * np.cos(centres)) <= half_w) & (
        np.abs(model.fy * r * np.sin(centres)) <= half_h
    )
    return np.nonzero(ok)[0]


def field_limit(model: FisheyeModel, rendered: np.ndarray) -> tuple[float | None, float | None, int]:
    """Median over usable azimuth bins of the outermost rendered angle (deg) and its radius (px).

    ``rendered`` is a boolean (height, width) mask of pixels the renderer filled.
    """
    v, u = np.nonzero(rendered)
    du, dv = (u - model.cx) / model.fx, (v - model.cy) / model.fy
    theta = model.theta_from_theta_d(np.hypot(du, dv))
    ok = np.isfinite(theta)  # pixels beyond the model's monotonic range carry no angle
    du, dv, theta = du[ok], dv[ok], theta[ok]
    az = np.arctan2(dv, du)
    rd = np.hypot(du, dv)
    bins = np.floor((az + math.pi) / (2 * math.pi) * N_BINS).astype(int) % N_BINS
    lim, rad = [], []
    for b in usable_bins(model):
        sel = bins == b
        if sel.any():
            i = int(np.argmax(theta[sel]))
            lim.append(math.degrees(float(theta[sel][i])))
            rad.append(float(rd[sel][i] * model.fx))
    if not lim:
        return None, None, 0
    return float(np.median(lim)), float(np.median(rad)), len(lim)


def marker_directions(model: FisheyeModel) -> list[tuple[tuple[float, float], np.ndarray]]:
    """Optical-frame unit rays at known (theta, azimuth) in degrees landing 6 px inside the frame."""
    margin_px = 6.0
    rays = [(0.0, 0.0)] + [(float(t), float(a)) for t in (20, 40, 60, 75, 85, 88) for a in range(0, 360, 45)]
    out = []
    for theta, az in rays:
        t, a = math.radians(theta), math.radians(az)
        d = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
        px = model.project(d[None])[0]
        inside_u = margin_px <= px[0] <= model.width - 1 - margin_px
        inside_v = margin_px <= px[1] <= model.height - 1 - margin_px
        if inside_u and inside_v:
            out.append(((theta, az), d))
    return out


def match_markers(mask: np.ndarray, predicted_px: np.ndarray) -> dict:
    """Centroids of connected blobs in ``mask`` matched to predicted (u, v) within 15 px; errors in pixels."""
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    cents = np.array(ndimage.center_of_mass(mask, lab, range(1, n + 1))) if n else np.zeros((0, 2))
    errs = []
    for p in predicted_px:
        if len(cents):
            dist = np.hypot(cents[:, 1] - p[0], cents[:, 0] - p[1])
            j = int(np.argmin(dist))
            if dist[j] < 15.0:
                errs.append(float(dist[j]))
    return {
        "found": len(errs),
        "expected": len(predicted_px),
        "blobs": int(n),
        "max_px": max(errs) if errs else None,
        "rms_px": float(np.sqrt(np.mean(np.square(errs)))) if errs else None,
    }
