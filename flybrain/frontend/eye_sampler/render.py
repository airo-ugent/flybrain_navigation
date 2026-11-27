"""Synthetic scenes rendered through the fisheye model (tests, D1 gate (a); docs/05 section 2.3).

A scene is a function of direction: ``scene(dirs)`` maps (n, 3) unit vectors in eye_origin axes to
luminance. Scenes are at infinity (no parallax). :func:`render` gives each camera's sampler image as the
mean over ``supersample`` x ``supersample`` rays per pixel, the area-downsampled image of a finer render.
Pixels without a ray under the lens law are 0.

Equirectangular panoramas (:func:`panorama_scene`): row i is elevation 90 - (i + 0.5) 180 / H deg, column
j is azimuth 180 - (j + 0.5) 360 / W deg (azimuth positive to the left, as phi in REP 103), sampled
bilinearly with wrap-around in azimuth.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np

from .camera import FisheyeCamera, FisheyeModel, base_cameras

Scene = Callable[[np.ndarray], np.ndarray]


def render(
    scene: Scene, cameras: tuple[FisheyeCamera, ...] | None = None, supersample: int = 3
) -> np.ndarray:
    """(n_cams, height, width) images of ``scene`` through each camera's fisheye model."""
    cams = cameras if cameras is not None else base_cameras()
    out = []
    for cam in cams:
        m = cam.model
        rays, ok = _subpixel_rays(m, int(supersample))
        vals = np.zeros(ok.shape)
        vals[ok] = np.asarray(scene(cam.to_base(rays[ok])), dtype=np.float64)
        cnt = ok.sum(axis=0)
        out.append(np.where(cnt > 0, vals.sum(axis=0) / np.maximum(cnt, 1), 0.0))
    return np.stack(out)


@lru_cache(maxsize=16)
def _subpixel_rays(model: FisheyeModel, s: int) -> tuple[np.ndarray, np.ndarray]:
    """(s*s, height, width, 3) optical rays on a regular sub-pixel grid and their validity."""
    offs = (np.arange(s) + 0.5) / s - 0.5
    uu, vv = model.pixel_grid()
    rays = np.stack([model.unproject(uu + dx, vv + dy) for dy in offs for dx in offs])
    ok = ~np.isnan(rays).any(axis=-1)
    rays.setflags(write=False)
    ok.setflags(write=False)
    return rays, ok


def panorama_scene(pano: np.ndarray) -> Scene:
    """Scene from an equirectangular (H, W) panorama (bilinear, azimuth wrap)."""
    pano = np.asarray(pano, dtype=np.float64)
    h, w = pano.shape

    def scene(d: np.ndarray) -> np.ndarray:
        az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        el = np.degrees(np.arcsin(np.clip(d[:, 2], -1.0, 1.0)))
        x = (180.0 - az) * w / 360.0 - 0.5
        y = (90.0 - el) * h / 180.0 - 0.5
        x0 = np.floor(x).astype(np.int64)
        y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)
        fx = x - np.floor(x)
        fy = np.clip(y - y0, 0.0, 1.0)
        xa, xb = x0 % w, (x0 + 1) % w
        top = pano[y0, xa] * (1 - fx) + pano[y0, xb] * fx
        bot = pano[y1, xa] * (1 - fx) + pano[y1, xb] * fx
        return top * (1 - fy) + bot * fy

    return scene


def rotated(scene: Scene, R: np.ndarray) -> Scene:
    """The scene rotated by R: what was seen along d is now seen along R d."""
    R = np.asarray(R, dtype=np.float64)
    return lambda d: scene(np.asarray(d) @ R)


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b (Rodrigues)."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    b = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-15:
        if c > 0:
            return np.eye(3)
        raise ValueError("antiparallel vectors: rotation not unique")
    k = v / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ang = np.arctan2(s, c)
    return np.eye(3) + np.sin(ang) * kx + (1 - np.cos(ang)) * kx @ kx


def rotation_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def point_source(direction: np.ndarray) -> Scene:
    """A small Gaussian spot of unit amplitude and angular s.d. 0.5 deg at ``direction``, on black."""
    v = np.asarray(direction, dtype=np.float64)
    v = v / np.linalg.norm(v)
    sig = np.radians(0.5)

    def scene(d: np.ndarray) -> np.ndarray:
        ang = 2.0 * np.arcsin(np.clip(np.linalg.norm(d - v, axis=-1) / 2.0, 0.0, 1.0))
        return np.exp(-(ang**2) / (2 * sig**2))

    return scene


def smooth_random_scene(seed: int, contrast: float = 0.4) -> Scene:
    """Mean 0.5 plus 24 plane waves of 25 deg wavelength, random directions and phases (band-limited)."""
    n_waves = 24
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(n_waves, 3))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    k *= 2 * np.pi / np.radians(25.0)
    ph = rng.uniform(0, 2 * np.pi, n_waves)
    amp = contrast / np.sqrt(n_waves / 2)

    def scene(d: np.ndarray) -> np.ndarray:
        return 0.5 + amp * np.cos(np.asarray(d) @ k.T + ph).sum(axis=-1)

    return scene
