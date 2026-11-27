"""Lattice stimuli for the flyvis front end: moving sine gratings and a looming disc with its controls.

Stimulus hygiene (docs/04 section 1.9 item 5) as far as the 721-column lattice allows:
- *Frame locking:* one frame per native step; frame k shows the stimulus at exactly t = k dt (sample and
  hold over the step), so no frame is dropped, doubled or interpolated, and the phase advance per frame is
  a fixed, recorded number.
- *Fixed grey surround:* every stimulus sits inside a circular aperture; columns outside it stay at the
  grey level (0.5) for the whole trial, as do all columns during the grey lead-in.
- *Matched luminance:* gratings are zero-mean around the grey level; the dimming control of the loom
  matches the loom's spatially summed luminance frame by frame.
- *Anti-aliasing:* each column averages the stimulus over 19 points of its hexagonal cell (a crude
  stand-in for the box filter flyvis was trained with), so disc edges are area-weighted.

Angles are in the lattice frame of :mod:`lattice` (0 deg along +x, 90 deg along +y); speeds in deg/s at
5.8 deg per column. Intensities are in [0, 1], flyvis' input range.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .lattice import LATTICE, HexLattice, hex_coords
from .pin import INTER_COLUMN_DEG, NATIVE_DT_S

GREY = 0.5


@dataclass(frozen=True)
class LatticeStimulus:
    """Frames on the lattice: ``frames`` is (n_frames, n_columns) float32 at step ``dt`` seconds."""

    frames: np.ndarray
    dt: float
    onset_frame: int
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def time(self) -> np.ndarray:
        """Frame times in seconds, 0 at stimulus onset."""
        return (np.arange(self.n_frames) - self.onset_frame) * self.dt


# 19 points of a hexagonal sub-lattice (two rings, 0.2 column apart) inside one column's cell.
_OFFSETS = HexLattice(*hex_coords(2)).xy * (0.4 / 2)


def _render(
    field_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    times: np.ndarray,
    lattice: HexLattice,
    aperture_deg: float,
    supersample: bool,
) -> np.ndarray:
    """Evaluate ``field_fn(x_deg, y_deg, t)`` per frame, averaged over each column's sub-points."""
    centres = lattice.xy  # (n, 2) in columns
    offsets = _OFFSETS if supersample else np.zeros((1, 2))
    pts = (centres[:, None, :] + offsets[None, :, :]) * INTER_COLUMN_DEG  # (n, s, 2) deg
    x, y = pts[..., 0], pts[..., 1]
    inside = np.hypot(centres[:, 0], centres[:, 1]) * INTER_COLUMN_DEG <= aperture_deg
    frames = np.full((len(times), len(centres)), GREY, dtype=np.float64)
    for k, t in enumerate(times):
        frames[k, inside] = field_fn(x[inside], y[inside], float(t)).mean(axis=1)
    return np.clip(frames, 0.0, 1.0).astype(np.float32)


def _timeline(pre_s: float, duration_s: float, post_s: float, dt: float) -> tuple[np.ndarray, int, int]:
    n_pre = round(pre_s / dt)
    n_stim = round(duration_s / dt)
    n_post = round(post_s / dt)
    for name, s, n in (
        ("pre_s", pre_s, n_pre),
        ("duration_s", duration_s, n_stim),
        ("post_s", post_s, n_post),
    ):
        if abs(n * dt - s) > 1e-9:
            raise ValueError(f"{name}={s} is not a whole number of frames at dt={dt}")
    return (np.arange(n_pre + n_stim + n_post) - n_pre) * dt, n_pre, n_stim


def sine_grating(
    direction_deg: float,
    speed_deg_s: float,
    period_deg: float = 30.0,
    contrast: float = 1.0,
    duration_s: float = 2.0,
    pre_s: float = 0.5,
    post_s: float = 0.0,
    dt: float = NATIVE_DT_S,
    aperture_deg: float = 12 * INTER_COLUMN_DEG,
    supersample: bool = True,
) -> LatticeStimulus:
    """A drifting sine grating moving towards ``direction_deg`` inside a grey-surround aperture.

    Grey (0.5) during the lead-in and outside the aperture; Michelson contrast ``contrast`` around 0.5
    inside it from onset. Frame k shows phase 2 pi (p . d - speed t_k) / period exactly.
    """
    if period_deg < 2 * INTER_COLUMN_DEG:
        raise ValueError(f"period {period_deg} deg is below two columns; it would alias on the lattice")
    tf = speed_deg_s / period_deg
    if tf >= 0.5 / dt:
        raise ValueError(f"temporal frequency {tf} Hz is at or above the frame Nyquist limit {0.5 / dt} Hz")
    times, n_pre, n_stim = _timeline(pre_s, duration_s, post_s, dt)
    d = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))])
    k = 2 * np.pi / period_deg

    def field_fn(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        if t < 0 or t >= duration_s - 1e-12:
            return np.full_like(x, GREY)
        return GREY + GREY * contrast * np.sin(k * (x * d[0] + y * d[1] - speed_deg_s * t))

    frames = _render(field_fn, times, LATTICE, aperture_deg, supersample)
    params = {
        "kind": "sine_grating",
        "direction_deg": float(direction_deg),
        "speed_deg_s": float(speed_deg_s),
        "period_deg": float(period_deg),
        "temporal_frequency_hz": float(tf),
        "phase_step_rad_per_frame": float(2 * np.pi * tf * dt),
        "contrast": float(contrast),
        "aperture_deg": float(aperture_deg),
        "n_stim_frames": int(n_stim),
        "supersample": bool(supersample),
    }
    return LatticeStimulus(frames, dt, n_pre, params)


def grating_set(
    directions_deg: Sequence[float] = tuple(range(0, 360, 45)),
    speeds_deg_s: Sequence[float] = (15.0, 30.0, 60.0),
    **kwargs: Any,
) -> tuple[np.ndarray, list[dict[str, Any]], LatticeStimulus]:
    """All direction x speed gratings as one batch (n_dir * n_speed, n_frames, n_columns).

    Returns the batch, the per-item params (direction-major) and the first stimulus for timing.
    """
    stims = [sine_grating(dd, ss, **kwargs) for dd in directions_deg for ss in speeds_deg_s]
    return np.stack([s.frames for s in stims]), [s.params for s in stims], stims[0]


def loom_angle_deg(t_to_collision: np.ndarray, l_over_v_s: float) -> np.ndarray:
    """Full angular size 2 atan(l / (v t)) of an approaching disc, t in seconds before collision."""
    t = np.maximum(np.asarray(t_to_collision, dtype=np.float64), 1e-9)
    return np.degrees(2 * np.arctan(l_over_v_s / t))


def looming_disc(
    kind: Literal["loom", "recede", "dim"] = "loom",
    l_over_v_s: float = 0.04,
    start_deg: float = 5.0,
    max_deg: float = 60.0,
    hold_s: float = 0.2,
    centre_deg: tuple[float, float] = (0.0, 0.0),
    disc_level: float = 0.0,
    pre_s: float = 0.5,
    dt: float = NATIVE_DT_S,
    aperture_deg: float = 12 * INTER_COLUMN_DEG,
) -> LatticeStimulus:
    """A dark disc expanding with the l/|v| law from ``start_deg`` to ``max_deg``, then held.

    ``recede`` plays the expansion backwards (same frames, reversed); ``dim`` is the luminance-matched
    control: a disc fixed at ``max_deg`` whose level falls so that the frame's summed luminance deficit
    equals the loom's in every frame. All share the timeline: grey lead-in, expansion, hold.
    """
    # expansion phase: from the time the disc subtends start_deg until it reaches max_deg
    t_start = l_over_v_s / np.tan(np.radians(start_deg) / 2)
    t_end = l_over_v_s / np.tan(np.radians(max_deg) / 2)
    n_exp = max(1, int(np.ceil((t_start - t_end) / dt)))
    n_hold = round(hold_s / dt)
    times, n_pre, _ = _timeline(pre_s, (n_exp + n_hold) * dt, 0.0, dt)
    sizes = np.full(len(times), np.nan)
    ttc = t_start - np.arange(n_exp + n_hold) * dt
    sizes[n_pre:] = np.minimum(loom_angle_deg(ttc, l_over_v_s), max_deg)
    if kind == "recede":
        sizes[n_pre:] = sizes[n_pre:][::-1]
    cx, cy = centre_deg

    def disc(radius_deg: float, level: float) -> Callable[[np.ndarray, np.ndarray, float], np.ndarray]:
        def fn(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
            return np.where(np.hypot(x - cx, y - cy) <= radius_deg, level, GREY)

        return fn

    loom_frames = np.empty((len(times), LATTICE.n_columns), dtype=np.float32)
    for k, size in enumerate(sizes):
        if np.isnan(size):
            loom_frames[k] = GREY
        else:
            loom_frames[k] = _render(
                disc(size / 2, disc_level), times[k : k + 1], LATTICE, aperture_deg, True
            )
    if kind in ("loom", "recede"):
        frames = loom_frames
    elif kind == "dim":
        full = _render(disc(max_deg / 2, disc_level), times[:1], LATTICE, aperture_deg, True)[0]
        full_deficit = float((GREY - full).sum())
        frames = np.empty_like(loom_frames)
        for k in range(len(times)):
            frac = float((GREY - loom_frames[k]).sum()) / full_deficit if full_deficit > 0 else 0.0
            frames[k] = GREY + frac * (full - GREY)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    params = {
        "kind": f"looming_disc_{kind}",
        "l_over_v_s": float(l_over_v_s),
        "start_deg": float(start_deg),
        "max_deg": float(max_deg),
        "n_expand_frames": int(n_exp),
        "n_hold_frames": int(n_hold),
        "centre_deg": [float(cx), float(cy)],
        "disc_level": float(disc_level),
        "aperture_deg": float(aperture_deg),
        "size_deg": [None if np.isnan(s) else float(s) for s in sizes],
    }
    return LatticeStimulus(frames.astype(np.float32), dt, n_pre, params)
