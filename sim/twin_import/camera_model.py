"""The base fisheyes' OpenCV fisheye (equidistant) model, numpy only.

Values are docs/05 section 2.1:
f = 460 px, principal point (960, 600), k = (0.07, 0.0061, -0.0018, -0.00037), 1920 x 1200. They seed
the twin until the on-robot calibration replaces them [measure].

OpenCV fisheye: theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8), r = f theta_d.
With these coefficients r(theta) rises only to about 122 deg (r about 1096 px) and then falls; the
frame corners (r up to 1132 px) lie beyond that and have no valid angle (the lens itself reaches about
109 deg, 218 deg diagonal). MAX_THETA_DEG bounds the inverse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class FisheyeModel:
    fx: float = 460.0
    fy: float = 460.0
    cx: float = 960.0
    cy: float = 600.0
    k: tuple[float, float, float, float] = (0.07, 0.0061, -0.0018, -0.00037)
    width: int = 1920
    height: int = 1200

    def scaled(self, width: int, height: int) -> FisheyeModel:
        """Intrinsics for an area-downsampled render (docs/05 section 2.3: 240 x 150, f = 57.5 px).

        Uses the pixel-centre convention of an area downsample: c' = (c + 0.5) s - 0.5.
        """
        sx, sy = width / self.width, height / self.height
        return replace(
            self,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
            width=width,
            height=height,
        )

    def theta_d(self, theta):
        """Normalised distorted radius of a ray theta (rad) off the boresight."""
        t = np.asarray(theta, dtype=float)
        t2 = t * t
        k1, k2, k3, k4 = self.k
        return t * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)

    def theta_from_theta_d(self, theta_d):
        """Invert theta_d(theta) by Newton's method; NaN beyond the monotonic range (MAX_THETA_DEG)."""
        td = np.asarray(theta_d, dtype=float)
        beyond = td > self.theta_d(math.radians(MAX_THETA_DEG))
        t = np.minimum(td, math.radians(MAX_THETA_DEG) * 0.9)
        k1, k2, k3, k4 = self.k
        for _ in range(30):
            t2 = t * t
            df = 1 + 3 * k1 * t2 + 5 * k2 * t2**2 + 7 * k3 * t2**3 + 9 * k4 * t2**4
            t = t - (self.theta_d(t) - td) / df
        return np.where(beyond, np.nan, t)

    def radius_px(self, theta) -> np.ndarray:
        """Image radius (px, along x) of a ray theta off the boresight."""
        return self.fx * self.theta_d(theta)

    def project(self, rays: np.ndarray) -> np.ndarray:
        """Optical-frame rays (N x 3; x right, y down, z forward) to pixel coordinates (N x 2)."""
        rays = np.asarray(rays, dtype=float)
        x, y, z = rays[:, 0], rays[:, 1], rays[:, 2]
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        td = self.theta_d(theta)
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.where(rho > 0, td / rho, 0.0)
        return np.stack([self.fx * x * scale + self.cx, self.fy * y * scale + self.cy], axis=1)

    def pixel_theta(self, u, v) -> np.ndarray:
        """Angle off the boresight (rad) of pixel centres (u, v)."""
        xd = (np.asarray(u, dtype=float) - self.cx) / self.fx
        yd = (np.asarray(v, dtype=float) - self.cy) / self.fy
        return self.theta_from_theta_d(np.hypot(xd, yd))

    def unproject(self, u, v) -> np.ndarray:
        """Pixel centres to unit optical-frame rays (N x 3)."""
        xd = (np.asarray(u, dtype=float) - self.cx) / self.fx
        yd = (np.asarray(v, dtype=float) - self.cy) / self.fy
        td = np.hypot(xd, yd)
        theta = self.theta_from_theta_d(td)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(td > 0, np.sin(theta) / td, 1.0)
        return np.stack([xd * s, yd * s, np.cos(theta)], axis=-1)

    def opencv_K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def opencv_D(self) -> np.ndarray:
        return np.array(self.k, dtype=float).reshape(4, 1)


MAX_THETA_DEG = 120.0  # r(theta) is monotonic to about 122 deg with the docs/05 coefficients
BASE_FISHEYE = FisheyeModel()
SAMPLER_SIZE = (240, 150)  # docs/05 section 2.3

# Platform simulator on Isaac Sim 6.0.1 (docs/02 section 4, docs/06 section 3.2): the fisheye renders
# only to 90.1 deg off the boresight, image circle 845.7 px (radius) at f = 460 px.
PLATFORM_FIELD_LIMIT_DEG = 90.1
PLATFORM_IMAGE_CIRCLE_PX = 845.7
SAMPLER_LIMIT_DEG = 88.0  # docs/05 section 2.3: no camera sampled beyond 88 deg


def vertical_half_field_deg() -> float:
    """Half the vertical field the base fisheye's frame height allows on the vertical meridian (deg)."""
    model = BASE_FISHEYE
    half = max(model.cy, model.height - 1 - model.cy) + 0.5
    return math.degrees(float(model.theta_from_theta_d(half / model.fy)))
