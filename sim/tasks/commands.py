"""The scripted HM-c command sequence of the twin episode: (v_x, omega) over 60 s; the command delay.

The first episode (20261007T172536Z) ran a 20 s script, recorded in its manifest. This one drives out
along the room's lane, pivots, drives back, turns, moves sideways (HM-c) and stops while people pass.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

# (start s, end s, v_x m/s, omega rad/s, label); v_y = kappa_c omega follows from HM-c
SCRIPT = (
    (0.0, 1.0, 0.0, 0.0, "stand"),
    (1.0, 4.0, 0.3, 0.25, "s-left"),
    (4.0, 7.0, 0.3, -0.25, "s-right"),
    (7.0, 19.5, 0.3, 0.0, "straight"),
    (19.5, 27.5, 0.0, -math.pi / 8, "pivot"),
    (27.5, 42.0, 0.3, 0.0, "back"),
    (42.0, 47.0, 0.25, 0.3, "turn"),
    (47.0, 52.0, 0.0, -0.4, "lateral"),
    (52.0, 60.0, 0.0, 0.0, "stop"),
)
EPISODE_S = 60.0
CONTROL_PERIOD_S = 0.020  # docs/05 section 1.2: sync every 20 ms of robot time
PHYSICS_DT_S = 0.005  # 200 Hz physics in lockstep [design]


def command(t: float) -> tuple[float, float, str]:
    """(v_x, omega, label) of the script at time t; zero after the end."""
    for start, end, vx, w, label in SCRIPT:
        if start <= t < end:
            return vx, w, label
    return 0.0, 0.0, "stop"


def ideal_path(start, jitter: float = 1.0, seconds: float = EPISODE_S) -> np.ndarray:
    """(T, 3) poses at each control step of the script with v_x scaled by ``jitter``, driven ideally
    (HM-c, saturation, smoothing, the twist held over the control period; no joint dynamics)."""
    from flybrain.readout import hmc
    from sim.twin_import.swerve import integrate

    pose, cmd, out = np.asarray(start, dtype=float), np.zeros(3), []
    for k in range(round(seconds / CONTROL_PERIOD_S)):
        out.append(pose)
        vx, w, _ = command(k * CONTROL_PERIOD_S)
        cmd = hmc.smooth(cmd, hmc.hm_c(hmc.saturate((jitter * vx, w))), CONTROL_PERIOD_S)
        pose = integrate(pose, cmd, CONTROL_PERIOD_S)
    return np.array(out)


class CommandDelay:
    """The command path's latency hook (docs/05 section 1.3): a twist sent at t reaches the base at t + delay.

    Resolved to the physics step; the base holds the newest twist that has arrived (zero before any).
    """

    def __init__(self, delay_s: float):
        self.delay = delay_s
        self.queue: deque = deque()
        self.current = None

    def send(self, t: float, twist) -> None:
        self.queue.append((t + self.delay, twist))

    def arrived(self, t: float):
        """The twist the base holds at time t; None until the first arrives."""
        while self.queue and self.queue[0][0] <= t + 1e-9:
            self.current = self.queue.popleft()[1]
        return self.current
