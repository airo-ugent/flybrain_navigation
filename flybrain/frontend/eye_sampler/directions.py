"""Viewing directions of the 721 flyvis columns in each eye (docs/05 section 2.2).

Two sources:

- ``eyemap``: the micro-CT eye map of Zhao et al. 2025 (``reiserlab/eyemap_T4``, GPL-3.0), read at run
  time from data/raw/eyemap_T4 with the safe R-data reader; nothing derived from it is committed. The
  measured right eye gives ``eye_R``; ``eye_L`` is its mirror image in the x-z plane (docs/05 1.1).
  flyvis (u, v) are anchored on the eye map's hexagonal (p, q) indices at the ommatidium on the equator
  row at the central meridian (see :func:`eyemap_directions`); flyvis columns without an ommatidium have
  no direction (``valid`` False) and are counted.
- ``analytic``: a declared placeholder without the GPL data (CI, synthetic tests): the flyvis lattice in
  degrees (5.8 deg per column) laid on the sphere by an azimuthal equidistant map around the eye centre
  (azimuth -70 deg for the right eye, the middle of the eye map's 20 deg contralateral to 160 deg
  behind, elevation 0).

Orientation of the flyvis lattice (docs/decisions/wp1-flyvis-pin.md): in flyvis' planar frame +x is
anterior (T4a, front-to-back, prefers 180 deg) and +y is dorsal (T4c, upward, prefers 90 deg). A step
+u is straight down and a step +v is anterior-down (x = 1.5 v / sqrt(3), y = -(u + v/2)).

Directions are unit vectors in ``eye_origin`` axes (x forward, y left, z up).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flybrain.frontend.flyvis_wrapper.lattice import LATTICE, HexLattice
from flybrain.frontend.flyvis_wrapper.pin import INTER_COLUMN_DEG

from .rdata import as_float, read_rdata

REPO_ROOT = Path(__file__).resolve().parents[3]
EYEMAP_COMMIT = "99d2a43123db636cedb55af9ff31a59657e7d17e"
EYEMAP_DIR = REPO_ROOT / "data" / "raw" / "eyemap_T4" / EYEMAP_COMMIT
EYEMAP_UCT = "data/microCT/20240701.RData"
EYEMAP_NB = "data/microCT/20240701_nb.RData"

EYES = ("R", "L")  # order of the eyes in every (2, 721) array
ANALYTIC_CENTRE_AZIMUTH_DEG = -70.0


@dataclass(frozen=True)
class EyeDirections:
    """Per-eye column directions: ``dirs`` (2, 721, 3) unit vectors, ``valid`` (2, 721)."""

    dirs: np.ndarray
    valid: np.ndarray
    source: str
    lattice: HexLattice = LATTICE

    def sha256(self) -> str:
        h = hashlib.sha256(self.source.encode())
        h.update(np.ascontiguousarray(np.where(self.valid[..., None], self.dirs, 0.0), dtype="<f8").tobytes())
        h.update(np.ascontiguousarray(self.valid, dtype=np.uint8).tobytes())
        return h.hexdigest()

    def azimuth_elevation_deg(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.dirs
        return np.degrees(np.arctan2(d[..., 1], d[..., 0])), np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))


def mirror_xz(d: np.ndarray) -> np.ndarray:
    """Mirror directions in the x-z plane (y -> -y): eye_R to eye_L (docs/05 1.1)."""
    out = np.array(d, dtype=np.float64, copy=True)
    out[..., 1] *= -1
    return out


def sph(az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)


def eye_tangent_frame(centre: np.ndarray, eye: str) -> np.ndarray:
    """(3, 3) rows: the eye's central direction, its anterior and its dorsal unit tangents.

    Anterior points forward for both eyes, so eye L's frame mirrors eye R's as its lattice does (docs/05
    1.1); these are the flyvis lattice axes +x and +y at the centre (docs/decisions/wp1-flyvis-pin.md).
    """
    c = np.asarray(centre, dtype=np.float64)
    c = c / np.linalg.norm(c)
    up = np.array([0.0, 0.0, 1.0])
    dors = up - (up @ c) * c
    n = np.linalg.norm(dors)
    if n < 1e-9:
        raise ValueError("eye centre at a pole: no anterior direction")
    dors /= n
    ant = np.cross(dors, c)
    if eye == "L":
        ant = -ant
    return np.stack([c, ant / np.linalg.norm(ant), dors])


def tangent_deg(d: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """(n, 2) azimuthal equidistant coordinates (deg) of directions d around frame[0], axes frame[1:].

    The inverse of the analytic placeholder's placement: a direction rho from the centre lands at
    distance rho (deg), so period, speed and aperture keep their registered values in degrees.
    """
    d = np.asarray(d, dtype=np.float64).reshape(-1, 3)
    c, ant, dors = frame
    rho = 2.0 * np.arcsin(np.clip(np.linalg.norm(d - c, axis=1) / 2.0, 0.0, 1.0))
    x, y = d @ ant, d @ dors
    n = np.hypot(x, y)
    r = np.degrees(rho) / np.where(n > 0, n, 1.0)
    return np.stack([np.where(n > 0, x * r, 0.0), np.where(n > 0, y * r, 0.0)], axis=1)


def _right_eye_frame(centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Anterior and dorsal unit tangents at ``centre`` for the right eye (anterior = increasing azimuth)."""
    up = np.array([0.0, 0.0, 1.0])
    ant = np.cross(up, centre)
    ant /= np.linalg.norm(ant)
    dors = np.cross(centre, ant)
    return ant, dors / np.linalg.norm(dors)


def analytic_directions() -> EyeDirections:
    """Placeholder directions: flyvis planar degrees, azimuthal equidistant around the eye centre."""
    centre = sph(np.asarray(ANALYTIC_CENTRE_AZIMUTH_DEG), np.asarray(0.0))
    ant, dors = _right_eye_frame(centre)
    xy = np.radians(LATTICE.xy_deg)
    rho = np.hypot(xy[:, 0], xy[:, 1])
    safe = np.where(rho > 0, rho, 1.0)
    tangent = (xy[:, :1] / safe[:, None]) * ant + (xy[:, 1:] / safe[:, None]) * dors
    right = np.cos(rho)[:, None] * centre + np.sin(rho)[:, None] * tangent
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    dirs = np.stack([right, mirror_xz(right)])
    source = f"analytic(az={ANALYTIC_CENTRE_AZIMUTH_DEG},spacing={INTER_COLUMN_DEG})"
    return EyeDirections(dirs, np.ones(dirs.shape[:2], dtype=bool), source)


def load_eyemap_right_eye() -> tuple[np.ndarray, np.ndarray]:
    """Right-eye ommatidia directions (n, 3) and integer hex indices (n, 2) = (p, q) from the eye map.

    Follows Fig_0.R: ``ucl_rot_sm[order(i_match), ][!ind_left_lens, ]`` are the smoothed ommatidia
    directions (lens minus cone, head frame x front, y left, z up, equator plane from the UP and DOWN
    cone labels) in lens order; ``ind_xy_right`` (proc_uCT.R, ``reghex``) gives each right-eye lens its
    hex index (p, q), with v = p + q pointing dorsally.
    """
    uct = read_rdata(EYEMAP_DIR / EYEMAP_UCT)
    nb = read_rdata(EYEMAP_DIR / EYEMAP_NB)
    ucl = as_float(uct["ucl_rot_sm"])
    i_match = as_float(uct["i_match"]).astype(np.int64) - 1
    left = as_float(uct["ind_left_lens"]).astype(bool)
    if sorted(i_match.tolist()) != list(range(len(i_match))):
        raise ValueError("eye map i_match is not a permutation")
    by_lens = ucl[np.argsort(i_match, kind="stable")]
    right_dirs = by_lens[~left]
    ixy = as_float(nb["ind_xy_right"])
    keep = ~np.isnan(ixy).any(axis=1)
    ixy = ixy[keep]
    idx = ixy[:, 0].astype(np.int64) - 1
    pq = np.rint(ixy[:, 1:3]).astype(np.int64)
    if len(set(map(tuple, pq.tolist()))) != len(pq) or len(set(idx.tolist())) != len(idx):
        raise ValueError("eye map hex indices are not unique")
    d = right_dirs[idx]
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    if np.median(d[:, 1]) >= 0:
        raise ValueError("eye map right eye does not look to the right (-y)")
    return d, pq


def _anchor(d: np.ndarray, pq: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Origin ommatidium and the eye map's up-anterior (e_A) and up-posterior (e_P) hex steps.

    Origin: among ommatidia within half an inter-ommatidial angle of the equator (elevation 0), the one
    at the median azimuth (the central meridian). Steps are oriented from the measured directions.
    """
    lookup = {tuple(x): i for i, x in enumerate(pq.tolist())}

    def mean_step(step: tuple[int, int]) -> np.ndarray:
        pairs = [
            (i, lookup[(p + step[0], q + step[1])])
            for (p, q), i in lookup.items()
            if (p + step[0], q + step[1]) in lookup
        ]
        a = np.array([i for i, _ in pairs])
        b = np.array([j for _, j in pairs])
        diff = d[b] - d[a]
        ant = np.cross(np.array([0.0, 0.0, 1.0]), d[a])
        ant /= np.linalg.norm(ant, axis=1, keepdims=True)
        return np.array([np.mean(np.einsum("ij,ij->i", diff, ant)), np.mean(diff[:, 2])])

    up = mean_step((1, 1))
    if up[1] <= 0:
        raise ValueError("eye map hex axis v = p + q does not point dorsally")
    sp, sq = mean_step((1, 0)), mean_step((0, 1))
    if sp[0] > 0 > sq[0]:
        e_a, e_p = np.array([1, 0]), np.array([0, 1])
    elif sq[0] > 0 > sp[0]:
        e_a, e_p = np.array([0, 1]), np.array([1, 0])
    else:
        raise ValueError(f"cannot orient the eye map hex axes: p {sp}, q {sq}")

    el = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1)))
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    pairs = [
        (i, lookup[(x[0] + e_a[0], x[1] + e_a[1])])
        for i, x in enumerate(pq.tolist())
        if (x[0] + e_a[0], x[1] + e_a[1]) in lookup
    ]
    a_idx, b_idx = np.array(pairs).T
    spacing = float(np.degrees(np.median(np.linalg.norm(d[b_idx] - d[a_idx], axis=1))))
    eq = np.flatnonzero(np.abs(el) < spacing / 2)
    if eq.size == 0:
        raise ValueError("no ommatidium near the equator")
    origin = int(eq[np.argsort(az[eq])[len(eq) // 2]])
    return origin, e_a, e_p


def eyemap_directions() -> EyeDirections:
    """flyvis column directions from the eye map (run time only; GPL-3.0, never committed).

    flyvis step +u (down) maps to -(e_A + e_P) and +v (anterior-down) to -e_P, so a column (u, v) takes
    the ommatidium at origin - u e_A - (u + v) e_P; columns without one stay invalid (grey).
    """
    omm, pq = load_eyemap_right_eye()
    origin, e_a, e_p = _anchor(omm, pq)
    lookup = {tuple(x): i for i, x in enumerate(pq.tolist())}
    o = pq[origin]
    right = np.zeros((LATTICE.n_columns, 3))
    valid = np.zeros(LATTICE.n_columns, dtype=bool)
    for c, (u, v) in enumerate(zip(LATTICE.u.tolist(), LATTICE.v.tolist(), strict=True)):
        key = tuple((o - u * e_a - (u + v) * e_p).tolist())
        if key in lookup:
            right[c] = omm[lookup[key]]
            valid[c] = True
    dirs = np.stack([right, mirror_xz(right)])
    return EyeDirections(dirs, np.stack([valid, valid]), f"eyemap_T4@{EYEMAP_COMMIT[:12]}")


def eyemap_available() -> bool:
    return (EYEMAP_DIR / EYEMAP_UCT).exists() and (EYEMAP_DIR / EYEMAP_NB).exists()


def default_directions() -> EyeDirections:
    """The eye map when downloaded, else the analytic placeholder."""
    return eyemap_directions() if eyemap_available() else analytic_directions()
