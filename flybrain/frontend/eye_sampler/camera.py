"""Base fisheye cameras: OpenCV fisheye (equidistant) model, poses in ``base_link`` (docs/05 2.1, 2.3).

Frames (docs/05 section 1.1): ``base_link`` x forward, y left, z up; each camera's body frame has +x
along the boresight, +y left, +z up (sim/assets/base/base.urdf); ``cam_k_optical`` has z along
the optical axis, x right, y down, on the image plane 5.8 mm behind the enclosure front face.
``eye_origin`` is the centroid of the four front faces, with axes parallel to ``base_link``.

Lens: OpenCV fisheye, theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8),
(u, v) = (cx, cy) + f theta_d (x, y) / sqrt(x^2 + y^2), with theta the angle from the optical axis
computed as atan2(sqrt(x^2 + y^2), z), so rays beyond 90 deg (the lens reaches 102 deg) are valid.
Pixel coordinates follow OpenCV: integer values at pixel centres.

The calibration values below are the base's nominal ones (docs/05 section 2.1, the same poses as the
base URDF, sim/assets/base/base.urdf); they seed W until the on-robot calibration replaces them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

import numpy as np

# Lens, ZED X One S with the 1.38 mm fisheye (docs/05 section 2.1).
FULL_WIDTH, FULL_HEIGHT = 1920, 1200
FOCAL_PX = 460.0
PRINCIPAL_PX = (960.0, 600.0)
DISTORTION = (0.07, 0.0061, -0.0018, -0.00037)
SAMPLER_FACTOR = 8  # area-downsampling to the 240 x 150 sampler image (docs/05 section 2.3)

# Enclosure front faces in base_link (m) and yaw (rad), roll and pitch 0 (docs/05 section 2.1).
CAMERA_IDS = ("C01", "C02", "C03", "C04")
CAMERA_NAMES = ("front", "rear", "left", "right")  # figure labels
FRONT_FACES = {
    "C01": (0.3248, 0.0, 0.246),
    "C02": (-0.3338, 0.0, 0.246),
    "C03": (0.0, 0.2838, 0.246),
    "C04": (0.0, -0.2838, 0.246),
}
YAW = {"C01": 0.0, "C02": np.pi, "C03": np.pi / 2, "C04": -np.pi / 2}
IMAGE_PLANE_OFFSET = 0.0058  # m behind the front face, along the boresight (datasheet_offset)

# Optical axes (columns: x right, y down, z forward) expressed in the camera body frame.
R_BODY_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ROS fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


@dataclass(frozen=True)
class FisheyeModel:
    """OpenCV fisheye intrinsics for an image of ``width`` x ``height`` pixels."""

    width: int
    height: int
    f: float
    cx: float
    cy: float
    k: tuple[float, float, float, float]

    @classmethod
    def zed_x_one_s(cls) -> FisheyeModel:
        return cls(FULL_WIDTH, FULL_HEIGHT, FOCAL_PX, PRINCIPAL_PX[0], PRINCIPAL_PX[1], DISTORTION)

    def downsampled(self, factor: int) -> FisheyeModel:
        """Intrinsics after area-downsampling by an integer ``factor``.

        A downsampled pixel j averages full pixels factor*j .. factor*j + factor - 1, whose centre lies at
        factor*j + (factor - 1)/2, so c' = (c + 0.5)/factor - 0.5 and f' = f/factor.
        """
        if self.width % factor or self.height % factor:
            raise ValueError(f"{self.width}x{self.height} is not divisible by {factor}")
        return replace(
            self,
            width=self.width // factor,
            height=self.height // factor,
            f=self.f / factor,
            cx=(self.cx + 0.5) / factor - 0.5,
            cy=(self.cy + 0.5) / factor - 0.5,
        )

    def theta_d(self, theta: np.ndarray) -> np.ndarray:
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _dtheta_d(self, theta: np.ndarray) -> np.ndarray:
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return 1.0 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))

    @property
    def theta_max(self) -> float:
        """Largest angle (rad, <= pi) up to which theta_d(theta) increases, so unproject is unique."""
        grid = np.linspace(0.0, np.pi, 20001)
        bad = np.flatnonzero(self._dtheta_d(grid) <= 0)
        return float(grid[bad[0] - 1]) if bad.size else float(np.pi)

    def theta_from_theta_d(self, td: np.ndarray) -> np.ndarray:
        """Invert the radial law by bisection on its monotonic range; NaN beyond it."""
        td = np.asarray(td, dtype=np.float64)
        tmax = self.theta_max
        tdmax = float(self.theta_d(np.asarray(tmax)))
        lo = np.zeros_like(td)
        hi = np.full_like(td, tmax)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            below = self.theta_d(mid) < td
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        th = 0.5 * (lo + hi)
        return np.where((td >= 0) & (td <= tdmax), th, np.nan)

    def project(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(..., 3) rays in the optical frame -> (u, v) pixel coordinates (OpenCV, pixel centres)."""
        rays = np.asarray(rays, dtype=np.float64)
        x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        scale = np.where(rho > 0, self.f * self.theta_d(theta) / np.where(rho > 0, rho, 1.0), 0.0)
        return self.cx + scale * x, self.cy + scale * y

    def unproject(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Pixel coordinates -> (..., 3) unit rays in the optical frame; NaN beyond the lens law."""
        mx = (np.asarray(u, dtype=np.float64) - self.cx) / self.f
        my = (np.asarray(v, dtype=np.float64) - self.cy) / self.f
        td = np.hypot(mx, my)
        th = self.theta_from_theta_d(td)
        s = np.where(td > 0, np.sin(th) / np.where(td > 0, td, 1.0), 1.0)
        return np.stack([s * mx, s * my, np.cos(th)], axis=-1)

    def pixel_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """(height, width) arrays of pixel-centre coordinates u (column) and v (row)."""
        vv, uu = np.mgrid[0 : self.height, 0 : self.width].astype(np.float64)
        return uu, vv

    def pixel_rays(self) -> np.ndarray:
        """(height, width, 3) optical-frame unit rays through the pixel centres."""
        return self.unproject(*self.pixel_grid())

    def pixel_solid_angles(self) -> np.ndarray:
        """(height, width) solid angle of each pixel (sr) from its four unprojected corners."""
        vv, uu = np.mgrid[0 : self.height + 1, 0 : self.width + 1].astype(np.float64) - 0.5
        c = self.unproject(uu, vv)
        a, b, cc, d = c[:-1, :-1], c[:-1, 1:], c[1:, 1:], c[1:, :-1]
        return np.abs(_tri_solid_angle(a, b, cc)) + np.abs(_tri_solid_angle(a, cc, d))

    def as_dict(self) -> dict[str, object]:
        return {**asdict(self), "k": list(self.k)}


def _tri_solid_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Solid angle of spherical triangles with unit-vector corners (Van Oosterom and Strackee)."""
    num = np.einsum("...i,...i", a, np.cross(b, c))
    den = 1.0 + np.einsum("...i,...i", a, b) + np.einsum("...i,...i", b, c) + np.einsum("...i,...i", c, a)
    return 2.0 * np.arctan2(num, den)


@dataclass(frozen=True)
class FisheyeCamera:
    """One base fisheye: lens model, orientation and position in ``base_link``.

    ``body_mask`` is a (height, width) boolean image, True where the pixel sees the robot (zero weight,
    docs/05 section 2.3). Until the WP0 images exist it is the all-visible placeholder (all False).
    """

    cam_id: str
    model: FisheyeModel
    R_base_optical: np.ndarray  # columns: optical x, y, z in base_link axes
    front_face: np.ndarray  # (3,) m in base_link
    body_mask: np.ndarray | None = field(default=None, compare=False)

    @property
    def boresight(self) -> np.ndarray:
        return self.R_base_optical[:, 2].copy()

    @property
    def image_plane(self) -> np.ndarray:
        """Optical-frame origin: the image plane, 5.8 mm behind the front face along the boresight."""
        return self.front_face - IMAGE_PLANE_OFFSET * self.boresight

    def mask(self) -> np.ndarray:
        """Body mask at the model's resolution (all False until measured)."""
        if self.body_mask is None:
            return np.zeros((self.model.height, self.model.width), dtype=bool)
        m = np.asarray(self.body_mask, dtype=bool)
        if m.shape != (self.model.height, self.model.width):
            raise ValueError(
                f"{self.cam_id}: body mask {m.shape} != image {(self.model.height, self.model.width)}"
            )
        return m

    def with_mask(self, mask: np.ndarray | None) -> FisheyeCamera:
        return replace(self, body_mask=None if mask is None else np.asarray(mask, dtype=bool))

    def with_model(self, model: FisheyeModel) -> FisheyeCamera:
        return replace(self, model=model, body_mask=None)

    def to_base(self, dirs_optical: np.ndarray) -> np.ndarray:
        """Optical-frame directions -> base_link (= eye_origin) axes."""
        return np.asarray(dirs_optical) @ self.R_base_optical.T

    def project_dirs(self, dirs_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.model.project(np.asarray(dirs_base) @ self.R_base_optical)

    def calibration_dict(self) -> dict[str, object]:
        return {
            "cam_id": self.cam_id,
            "model": self.model.as_dict(),
            "R_base_optical": np.round(self.R_base_optical, 12).tolist(),
            "front_face": np.round(self.front_face, 9).tolist(),
        }


def _make_camera(cam_id: str, model: FisheyeModel, xyz, roll: float, pitch: float, yaw: float):
    r_body = rpy_matrix(roll, pitch, yaw)
    return FisheyeCamera(cam_id, model, r_body @ R_BODY_OPTICAL, np.asarray(xyz, dtype=np.float64))


def base_cameras(factor: int = SAMPLER_FACTOR) -> tuple[FisheyeCamera, ...]:
    """C01 to C04 with the base URDF's poses and the seed intrinsics, at the sampler resolution by default."""
    model = FisheyeModel.zed_x_one_s().downsampled(factor)
    return tuple(_make_camera(cid, model, FRONT_FACES[cid], 0.0, 0.0, YAW[cid]) for cid in CAMERA_IDS)


def eye_origin(cameras: tuple[FisheyeCamera, ...]) -> np.ndarray:
    """Centroid of the four enclosure front faces in base_link (docs/05 1.1: (-0.002, 0, 0.246) m)."""
    return np.mean([c.front_face for c in cameras], axis=0)


def calibration_sha256(cameras: tuple[FisheyeCamera, ...]) -> str:
    """SHA-256 of the camera calibration (intrinsics, poses, body masks)."""
    h = hashlib.sha256()
    for c in cameras:
        h.update(json.dumps(c.calibration_dict(), sort_keys=True).encode())
        h.update(np.packbits(c.mask()).tobytes())
    return h.hexdigest()
