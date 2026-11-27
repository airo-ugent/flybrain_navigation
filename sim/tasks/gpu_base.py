"""The kinematic swerve base for all environments at once, in torch on the simulation device [design].

The same rules as sim/twin_import/swerve.py (inverse kinematics with the module flip, least-squares
forward kinematics, midpoint planar integration), batched over environments so the physics loop never
leaves the GPU. Rows are environments; poses (x, y, yaw) are in each environment's frame.
"""

from __future__ import annotations

import torch

from sim.twin_import.swerve import steer_rule
from sim.twin_import.swerve import wrap as wrap  # re-exported: t1_batch wraps yaw errors with gb.wrap


class Base:
    """The swerve geometry on a device, in float64: steer axes and wheel radius."""

    def __init__(self, xy, wheel_radius: float, device):
        self.xy = torch.as_tensor(xy, device=device, dtype=torch.float64)  # (4, 2) steer axes, module order
        self.r = wheel_radius
        a = torch.zeros(8, 3, device=device, dtype=torch.float64)
        a[:4, 0], a[:4, 2] = 1.0, -self.xy[:, 1]
        a[4:, 1], a[4:, 2] = 1.0, self.xy[:, 0]
        self.pinv = torch.linalg.pinv(a)  # (3, 8): least squares of the module velocities

    def inverse(self, twist, steer_now):
        """(N, 3) twists and (N, 4) current steer angles to steer targets and wheel rates (N, 4), by
        swerve.steer_rule."""
        mx = twist[:, :1] - twist[:, 2:] * self.xy[:, 1]
        my = twist[:, 1:2] + twist[:, 2:] * self.xy[:, 0]
        return steer_rule(mx, my, steer_now, self.r, torch)

    def forward(self, steer, wheel_rate):
        """Least-squares body twists (N, 3) from steer angles and wheel rates (N, 4)."""
        v = wheel_rate * self.r
        return torch.cat([v * torch.cos(steer), v * torch.sin(steer)], 1) @ self.pinv.T


def integrate(pose, twist, dt: float):
    """Planar poses (N, 3) moved by body twists (N, 3) over dt (midpoint heading)."""
    mid = pose[:, 2] + 0.5 * twist[:, 2] * dt
    c, s = torch.cos(mid), torch.sin(mid)
    return torch.stack(
        [
            pose[:, 0] + (c * twist[:, 0] - s * twist[:, 1]) * dt,
            pose[:, 1] + (s * twist[:, 0] + c * twist[:, 1]) * dt,
            pose[:, 2] + twist[:, 2] * dt,
        ],
        1,
    )


def root_pose(pose, origins):
    """(N, 7) world root poses (x, y, z, qx, qy, qz, qw) of planar poses on the environment origins."""
    h = pose[:, 2] / 2
    zero = torch.zeros_like(h)
    xyz = origins + torch.stack([pose[:, 0], pose[:, 1], zero], 1)
    return torch.cat([xyz, torch.stack([zero, zero, torch.sin(h), torch.cos(h)], 1)], 1)


def root_velocity(pose, twist):
    """(N, 6) world velocities (linear, angular) of body twists at planar poses."""
    c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    zero = torch.zeros_like(c)
    vx, vy = c * twist[:, 0] - s * twist[:, 1], s * twist[:, 0] + c * twist[:, 1]
    return torch.stack([vx, vy, zero, zero, zero, twist[:, 2]], 1)


def yaw(quat):
    """Yaw of (N, 4) (x, y, z, w) quaternions."""
    x, y, z, w = quat.unbind(1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
