"""Latency injection and dropout augmentation (docs/05 1.3 and 2.8; docs/04 1.7 T4.S and 1.10).

Latency. The twin runs in lockstep, so the terms of docs/05 1.3 that it does not model are injected:
capture (L_cap), the wait for the sync boundary (L_sync) and ROS 2 transport (L_ros); the link is 0 in
simulation and onboard, and the core, front-end hold, readout filter, command smoothing and steering
are simulated. LATENCY_MS holds each term's declared bounds until E1 (bench, mid-December 2026) and WP5
(robot) measure them; a term is drawn uniformly between its bounds [design], once per episode, and the
sum is applied as the command delay in closed loop (sim.tasks.commands.CommandDelay) or as a frame
delay on the cached front-end currents in open loop (``delay_frames``).

Dropout, the seen set T4.S (docs/04 1.7, design): with P_CAMERA_LOSS per episode the left, right or rear
camera is lost for the whole episode (one of the three, uniform [stand-in reading]); its columns come from
the input map's W for that lost camera (``m.sampler(lost)``, cached as its own front-end condition), never
from masking nominal columns. Transient frame loss of up to 200 ms repeats the last frame set (docs/05
2.8): ``frame_loss`` draws the pattern, ``hold`` applies it. Scan dropout acts at the range encoders,
never at L0: ``lidar_off`` (T4.5; with the cameras' T4.4 condition, T4.6 sonar only), ``hold`` for
transient scan loss.
"""

from __future__ import annotations

import math

import numpy as np

LATENCY_MS = {"L_cap": (10.0, 35.0), "L_sync": (0.0, 21.0), "L_ros": (0.0, 10.0)}  # declared bounds
P_CAMERA_LOSS = 0.2
SEEN_LOST = ("C02", "C03", "C04")  # rear, left, right (docs/05 2.1)
FRAME_LOSS_MAX_S = 0.2
FRAME_LOSS_RATE_HZ = 0.1  # loss events per second of robot time [stand-in: not registered]


def sample_latency(rng: np.random.Generator) -> dict[str, float]:
    """One episode's latency terms in ms, each uniform between its bounds."""
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in LATENCY_MS.items()}


def total_s(latency_ms: dict[str, float]) -> float:
    """Injected latency in s: the sum of the terms (the CommandDelay argument)."""
    return sum(latency_ms.values()) / 1000.0


def delay_frames_n(delay_s: float, period_s: float) -> int:
    """Frames of delay: the newest frame at least ``delay_s`` old is ceil(delay / period) frames back."""
    return math.ceil(delay_s / period_s - 1e-9)


def delay_frames(x: np.ndarray, n: int, first: np.ndarray) -> np.ndarray:
    """(T, ...) per-frame array delayed by n frames; the first n rows take ``first`` (e.g. the cache's
    grey_current, the front end's steady state before any frame). Exact on cached currents, since the
    front end is time-invariant from its grey steady state."""
    head = np.broadcast_to(first, (min(n, len(x)), *x.shape[1:]))
    return np.concatenate([head, x[: max(len(x) - n, 0)]]).astype(x.dtype)


def lost_camera(rng: np.random.Generator) -> str | None:
    """The camera lost for a whole episode of the seen set, or None."""
    return str(rng.choice(SEEN_LOST)) if rng.random() < P_CAMERA_LOSS else None


def frame_loss(rng: np.random.Generator, n_frames: int, period_s: float) -> np.ndarray:
    """(n_frames,) bool, True on lost frames: Poisson events at FRAME_LOSS_RATE_HZ, each lasting a whole
    number of frames uniform from 1 to FRAME_LOSS_MAX_S / period_s."""
    lost = np.zeros(n_frames, dtype=bool)
    n_events = rng.poisson(FRAME_LOSS_RATE_HZ * n_frames * period_s)
    longest = max(1, int(FRAME_LOSS_MAX_S / period_s + 1e-9))
    for start, length in zip(
        rng.integers(0, n_frames, n_events), rng.integers(1, longest + 1, n_events), strict=True
    ):
        lost[start : start + length] = True
    return lost


def hold(x: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """(T, ...) per-frame array with each lost frame replaced by the last kept one (frame 0 is kept).

    On cached columns, followed by the front end, this is docs/05 2.8 exactly; on cached currents it
    approximates it (the front end's response to the held frame is not recomputed)."""
    idx = np.where(lost, 0, np.arange(len(lost)))
    return x[np.maximum.accumulate(idx)]


def lidar_off(scan: np.ndarray) -> np.ndarray:
    """Scans as the range encoders see them with both lidars removed (T4.5): no return on any ray."""
    return np.full_like(scan, np.inf)
