"""Swerve model of the twin: inverse and forward kinematics.

numpy only. Geometry comes from the twin URDF (steer joint origins, wheel collision radius). HM-c,
saturation and smoothing (docs/05 sections 6.3 and 6.7) are flybrain.readout.hmc, shared with the
teacher; after them the swerve inverse kinematics delta_i = atan2(v_y + omega x_i, v_x - omega y_i). The
steering-rate limit and the module-flip logic of the real base are measured
by system identification (docs/02 section 3.3); until then a module flips (steer + pi, wheel reversed)
whenever that turns it by less than 90 deg [design].
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

MODULES = ("fl", "fr", "rl", "rr")
STOP_SPEED = 1e-4  # m/s, below which a module keeps its steer angle
STEER_EDGE = 1.5 * math.pi  # rad: targets stay within +-STEER_EDGE, clear of the joint's +-2 pi wrap


@dataclass(frozen=True)
class Swerve:
    xy: np.ndarray  # (4, 2) steer axes in base_link, order MODULES
    wheel_radius: float

    @classmethod
    def from_urdf(cls, urdf_path) -> Swerve:
        """Steer axes from the steer_<m> joint origins; wheel radius from wheel_fl's collision sphere."""
        from sim.twin_import.urdf_model import UrdfModel

        model = UrdfModel.read(urdf_path)
        xy = np.array([model.joints[f"steer_{m}"].xyz[:2] for m in MODULES])
        text = model.path.read_text(encoding="utf-8")
        link = re.search(r'<link name="wheel_fl">.*?</link>', text, re.S)
        radius = re.search(r'<sphere radius="([0-9.eE+-]+)"', link.group(0)) if link else None
        if radius is None:
            raise ValueError("no collision sphere on wheel_fl")
        return cls(xy=xy, wheel_radius=float(radius.group(1)))

    @property
    def steer_joints(self) -> list[str]:
        return [f"steer_{m}" for m in MODULES]

    @property
    def drive_joints(self) -> list[str]:
        return [f"drive_{m}" for m in MODULES]

    def inverse(self, twist, steer_now) -> tuple[np.ndarray, np.ndarray]:
        """Twist (v_x, v_y, omega) to steer targets (rad) and wheel rates, by steer_rule."""
        vx, vy, w = twist
        mx = vx - w * self.xy[:, 1]
        my = vy + w * self.xy[:, 0]
        return steer_rule(mx, my, np.asarray(steer_now, dtype=float), self.wheel_radius, np)

    def forward(self, steer, wheel_rate) -> np.ndarray:
        """Least-squares body twist (v_x, v_y, omega) from steer angles and wheel rates."""
        v = np.asarray(wheel_rate, dtype=float) * self.wheel_radius
        steer = np.asarray(steer, dtype=float)
        b = np.concatenate([v * np.cos(steer), v * np.sin(steer)])
        a = np.zeros((8, 3))
        a[:4, 0], a[:4, 2] = 1.0, -self.xy[:, 1]
        a[4:, 1], a[4:, 2] = 1.0, self.xy[:, 0]
        return np.linalg.lstsq(a, b, rcond=None)[0]


def integrate(pose, twist, dt: float) -> np.ndarray:
    """Planar pose (x, y, yaw) moved by a body twist over dt (midpoint heading)."""
    x, y, yaw = pose
    vx, vy, w = twist
    mid = yaw + 0.5 * w * dt
    c, s = math.cos(mid), math.sin(mid)
    return np.array([x + (c * vx - s * vy) * dt, y + (s * vx + c * vy) * dt, yaw + w * dt])


def steer_rule(mx, my, steer_now, wheel_radius: float, xp):
    """Module velocities (mx, my) and current steer angles to steer targets and wheel rates.

    xp is numpy here and torch in sim.tasks.gpu_base, so one rule serves both without torch in this module.
    The target is the one nearest the current angle, unless that lies beyond +-STEER_EDGE: then the module
    takes the flipped direction, pi closer to zero, with the wheel reversed. The simulator reports a
    continuous joint wrapped into [-2 pi, 2 pi]; a target held across that wrap, or beyond it, made the
    position drive spin the module and turn the base (docs/decisions/wp3-pose-check-bound.md). One shift
    suffices for any reading in [-2 pi, 2 pi]. A stopped module keeps its angle.
    """
    speed = xp.hypot(mx, my)
    turn = wrap(xp.atan2(my, mx) - steer_now)
    flip = abs(turn) > math.pi / 2
    turn = xp.where(flip, wrap(turn + math.pi), turn)
    speed = xp.where(flip, -speed, speed)
    stopped = abs(speed) < STOP_SPEED
    steer = steer_now + turn
    out = ~stopped & (abs(steer) > STEER_EDGE)
    steer = xp.where(out, steer - xp.sign(steer) * math.pi, steer)
    speed = xp.where(out, -speed, speed)
    steer = xp.where(stopped, steer_now, steer)
    return steer, xp.where(stopped, 0.0, speed / wheel_radius)


def wrap(a):
    """Angles wrapped to [-pi, pi), for numpy arrays and torch tensors alike."""
    return (a + math.pi) % (2 * math.pi) - math.pi
