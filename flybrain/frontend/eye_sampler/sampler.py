"""Pixel-to-column sampling matrices W and ``sample(frames)`` (docs/05 section 2.3).

For column c with direction v_c and pixel i of camera k_i with ray u_i (eye_origin axes),

    p_c = sum_i w_ci Y_i / sum_i w_ci,   w_ci = Omega_i m_i a_{c k_i} exp(-angle(u_i, v_c)^2 / (2 sigma^2)),

sigma = FWHM / (2 sqrt(2 ln 2)), cut at 3 sigma. a_ck: nearest boresight, with a raised-cosine feather over
+/- ``feather_deg`` around the seam between the nearest and the second-nearest camera (the great circle
equidistant from both boresights, 45 deg from each for adjacent base cameras); the two weights sum to 1.
m_i is 0 on the body mask, beyond ``cut_deg`` (88 deg) off the boresight and where the lens law has no
ray. A column is covered when its kernel mass sum_i w_ci reaches ``min_coverage`` (one half) of the
full-sphere kernel mass K0 (the same kernel integrated over the 3-sigma cap); uncovered columns,
and columns without a direction, take the grey value. The normalisation is joint over the cameras, as
in the formula; because Omega_i makes each camera's kernel mass its solid-angle integral, inside the
feather this equals the a-weighted cross-fade of the two cameras' own estimates.

W is stored per camera as a (n_eyes * 721, height * width) CSR matrix whose rows already carry the
normalisation, so ``p = sum_k W_k y_k`` and grey is added for uncovered columns.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from flybrain.frontend.flyvis_wrapper.stimuli import GREY

from .camera import FisheyeCamera, base_cameras, calibration_sha256
from .directions import EYES, EyeDirections, default_directions

FWHM_DEG = 5.0  # docs/05 2.3 [verify: value]; 7.7 to 9.5 deg are sensitivity variants
KERNEL_SIGMAS = 3.0
CUT_DEG = 88.0
FEATHER_DEG = 5.0
MIN_COVERAGE = 0.5
SAMPLER_VERSION = "eye_sampler/2"  # bump whenever W would change for the same inputs (cache key)


def fwhm_to_sigma(fwhm_deg: float) -> float:
    return fwhm_deg / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def kernel_full_mass(sigma_rad: float, n_sigmas: float = KERNEL_SIGMAS) -> float:
    """K0: integral of exp(-theta^2 / 2 sigma^2) over the spherical cap theta <= n_sigmas sigma (sr)."""
    th = np.linspace(0.0, n_sigmas * sigma_rad, 20001)
    f = np.exp(-(th**2) / (2 * sigma_rad**2)) * np.sin(th)
    return float(2.0 * np.pi * np.trapezoid(f, th))


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (rad) between unit vectors, stable for small angles."""
    return 2.0 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) / 2.0, 0.0, 1.0))


@dataclass(frozen=True)
class SamplerParams:
    fwhm_deg: float = FWHM_DEG
    kernel_sigmas: float = KERNEL_SIGMAS
    cut_deg: float = CUT_DEG
    feather_deg: float = FEATHER_DEG
    min_coverage: float = MIN_COVERAGE
    grey: float = GREY
    dropped: tuple[str, ...] = ()

    @property
    def sigma_rad(self) -> float:
        return float(np.radians(fwhm_to_sigma(self.fwhm_deg)))

    def as_dict(self) -> dict[str, object]:
        return {
            "fwhm_deg": self.fwhm_deg,
            "kernel_sigmas": self.kernel_sigmas,
            "cut_deg": self.cut_deg,
            "feather_deg": self.feather_deg,
            "min_coverage": self.min_coverage,
            "grey": self.grey,
            "dropped": list(self.dropped),
            "version": SAMPLER_VERSION,
        }


def assignment(dirs: np.ndarray, boresights: np.ndarray, feather_deg: float = FEATHER_DEG) -> np.ndarray:
    """a_ck (n, n_cams): nearest boresight with a raised-cosine feather at the seam to the second nearest.

    d is the signed angle from the column to the great circle equidistant from the two boresights,
    positive towards the nearest; a_nearest = (1 + sin(pi d / (2 F))) / 2 for d < F, else 1, and the
    second nearest gets 1 - a_nearest.
    """
    dirs = np.asarray(dirs, dtype=np.float64)
    if len(boresights) == 1:  # one camera left (T4.3): it takes every column
        return np.ones((len(dirs), 1))
    cos = dirs @ boresights.T
    order = np.argsort(-cos, axis=1, kind="stable")
    k1, k2 = order[:, 0], order[:, 1]
    n = boresights[k1] - boresights[k2]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = np.degrees(np.arcsin(np.clip(np.einsum("ij,ij->i", dirs, n), -1.0, 1.0)))
    ramp = np.where(
        d >= feather_deg,
        1.0,
        0.5 * (1.0 + np.sin(np.pi * np.clip(d, -feather_deg, feather_deg) / (2.0 * feather_deg))),
    )
    a = np.zeros((len(dirs), len(boresights)))
    rows = np.arange(len(dirs))
    a[rows, k1] = ramp
    a[rows, k2] += 1.0 - ramp
    return a


@dataclass
class SamplerMatrix:
    """Per-camera sampling matrices and their metadata."""

    W: dict[str, sp.csr_matrix]
    covered: np.ndarray  # (n_eyes, 721) bool
    coverage: np.ndarray  # (n_eyes, 721) kernel mass / K0, body mask applied
    coverage_unmasked: np.ndarray  # (n_eyes, 721) the same before the body mask
    assignment: np.ndarray  # (n_eyes, 721, n_cams) a_ck
    cam_ids: tuple[str, ...]
    image_shape: tuple[int, int]
    params: SamplerParams
    calibration_sha256: str
    directions_sha256: str
    directions_source: str
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n_eyes(self) -> int:
        return self.covered.shape[0]

    @property
    def n_columns(self) -> int:
        return self.covered.shape[1]

    def sha256(self) -> str:
        """SHA-256 of W (CSR arrays, little-endian), covered mask, params and input hashes."""
        h = hashlib.sha256()
        h.update(
            json.dumps(
                {
                    "params": self.params.as_dict(),
                    "calibration": self.calibration_sha256,
                    "directions": self.directions_sha256,
                    "cams": list(self.cam_ids),
                    "shape": list(self.image_shape),
                },
                sort_keys=True,
            ).encode()
        )
        for k in self.cam_ids:
            w = self.W[k]
            for arr, dt in ((w.indptr, "<i8"), (w.indices, "<i8"), (w.data, "<f8")):
                h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
        h.update(np.ascontiguousarray(self.covered, dtype=np.uint8).tobytes())
        return h.hexdigest()

    def sample(self, frames: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
        """Luminance frames -> column values (n_eyes, 721), or (T, n_eyes, 721) for a batch.

        ``frames``: (4, height, width) or (T, 4, height, width) in camera order C01..C04, or a dict by
        camera id; full-resolution frames (8x the sampler size) are area-downsampled first.
        """
        stack = self._stack(frames)
        batch = stack.ndim == 4
        if not batch:
            stack = stack[None]
        t = stack.shape[0]
        out = np.zeros((self.n_eyes * self.n_columns, t))
        for j, k in enumerate(self.cam_ids):
            if self.W[k].nnz:
                out += self.W[k] @ stack[:, j].reshape(t, -1).T
        out = out.T.reshape(t, self.n_eyes, self.n_columns)
        out[:, ~self.covered] = self.params.grey
        return out if batch else out[0]

    def _stack(self, frames: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
        if isinstance(frames, dict):
            frames = np.stack([np.asarray(frames[k], dtype=np.float64) for k in self.cam_ids], axis=-3)
        arr = np.asarray(frames, dtype=np.float64)
        h, w = self.image_shape
        if arr.shape[-3] != len(self.cam_ids):
            raise ValueError(f"expected {len(self.cam_ids)} cameras on axis -3, got shape {arr.shape}")
        if arr.shape[-2:] != (h, w):
            fh, fw = arr.shape[-2:]
            if fh % h or fw % w or fh // h != fw // w:
                raise ValueError(f"frame size {(fh, fw)} is neither {(h, w)} nor an integer multiple")
            arr = area_downsample(arr, fh // h)
        return arr

    # -- persistence (npz without pickle, json metadata) -------------------------------------------

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "covered": self.covered,
            "coverage": self.coverage,
            "coverage_unmasked": self.coverage_unmasked,
            "assignment": self.assignment,
        }
        for k in self.cam_ids:
            w = self.W[k]
            arrays[f"{k}_indptr"], arrays[f"{k}_indices"], arrays[f"{k}_data"] = w.indptr, w.indices, w.data
        tmp = directory / "W.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(directory / "W.npz")
        meta = {
            "sha256": self.sha256(),
            "params": self.params.as_dict(),
            "cam_ids": list(self.cam_ids),
            "image_shape": list(self.image_shape),
            "calibration_sha256": self.calibration_sha256,
            "directions_sha256": self.directions_sha256,
            "directions_source": self.directions_source,
            "meta": self.meta,
        }
        (directory / "W.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return directory

    @classmethod
    def load(cls, directory: Path) -> SamplerMatrix:
        directory = Path(directory)
        meta = json.loads((directory / "W.json").read_text())
        p = dict(meta["params"])
        p.pop("version", None)
        p["dropped"] = tuple(p["dropped"])
        h, w = meta["image_shape"]
        with np.load(directory / "W.npz", allow_pickle=False) as z:
            covered = z["covered"]
            shape = (covered.size, h * w)
            mats = {
                k: sp.csr_matrix((z[f"{k}_data"], z[f"{k}_indices"], z[f"{k}_indptr"]), shape=shape)
                for k in meta["cam_ids"]
            }
            out = cls(
                mats,
                covered,
                z["coverage"],
                z["coverage_unmasked"],
                z["assignment"],
                tuple(meta["cam_ids"]),
                (h, w),
                SamplerParams(**p),
                meta["calibration_sha256"],
                meta["directions_sha256"],
                meta["directions_source"],
                meta.get("meta", {}),
            )
        if out.sha256() != meta["sha256"]:
            raise ValueError(f"{directory}: W hash mismatch")
        return out


def area_downsample(img: np.ndarray, factor: int) -> np.ndarray:
    """Mean over factor x factor blocks of the last two axes."""
    h, w = img.shape[-2:]
    if h % factor or w % factor:
        raise ValueError(f"{(h, w)} not divisible by {factor}")
    return img.reshape(*img.shape[:-2], h // factor, factor, w // factor, factor).mean(axis=(-3, -1))


def _assign(cams: tuple[FisheyeCamera, ...], dirs: np.ndarray, params: SamplerParams) -> np.ndarray:
    """a_ck over all cameras; dropped cameras get no share."""
    present = np.array([c.cam_id not in params.dropped for c in cams])
    bores = np.stack([c.boresight for c in cams])
    a = np.zeros((len(dirs), len(cams)))
    a[:, present] = assignment(dirs, bores[present], params.feather_deg)
    return a


def _kernel_masses(
    cams: tuple[FisheyeCamera, ...], dirs: np.ndarray, a: np.ndarray, params: SamplerParams, use_mask: bool
) -> tuple[list[sp.coo_matrix], np.ndarray]:
    """Unnormalised w_ci per camera (COO, n x pixels) and the total mass per column.

    m_i: a ray exists, within ``cut_deg`` of the boresight, off the body mask (``use_mask``), camera kept.
    """
    sigma = params.sigma_rad
    radius = params.kernel_sigmas * sigma
    chord = 2.0 * np.sin(radius / 2.0)
    mats: list[sp.coo_matrix] = []
    total = np.zeros(len(dirs))
    for j, cam in enumerate(cams):
        rays = cam.model.pixel_rays()
        with np.errstate(invalid="ignore"):
            off_deg = np.degrees(np.arccos(np.clip(np.nan_to_num(rays[..., 2], nan=-1.0), -1, 1)))
        ok = ~np.isnan(rays).any(axis=-1) & (off_deg <= params.cut_deg)
        if use_mask:
            ok &= ~cam.mask()
        if cam.cam_id in params.dropped:
            ok[:] = False
        rays = cam.to_base(rays).reshape(-1, 3)
        omega = cam.model.pixel_solid_angles().ravel()
        pix = np.flatnonzero(ok.ravel())
        rows_l, cols_l, vals_l = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [np.zeros(0)]
        cand = np.flatnonzero(a[:, j] > 0)
        if pix.size and cand.size:
            tree = cKDTree(rays[pix])
            hits = tree.query_ball_point(dirs[cand], r=chord)
            for c, hit in zip(cand, hits, strict=True):
                if not hit:
                    continue
                idx = pix[np.asarray(hit, dtype=np.int64)]
                ang = angle_between(rays[idx], dirs[c])
                keep = ang <= radius
                idx, ang = idx[keep], ang[keep]
                wv = omega[idx] * a[c, j] * np.exp(-(ang**2) / (2.0 * sigma**2))
                rows_l.append(np.full(idx.size, c))
                cols_l.append(idx)
                vals_l.append(wv)
        r, cc, v = np.concatenate(rows_l), np.concatenate(cols_l), np.concatenate(vals_l)
        m = sp.coo_matrix((v, (r, cc)), shape=(len(dirs), cam.model.height * cam.model.width))
        mats.append(m)
        total += np.asarray(m.sum(axis=1)).ravel()
    return mats, total


def build_sampler(
    cameras: tuple[FisheyeCamera, ...] | None = None,
    directions: EyeDirections | None = None,
    params: SamplerParams | None = None,
) -> SamplerMatrix:
    """Build the per-camera W for both eyes (offline, once per calibration)."""
    cams = cameras if cameras is not None else base_cameras()
    eyes = directions if directions is not None else default_directions()
    prm = params if params is not None else SamplerParams()
    shapes = {(c.model.height, c.model.width) for c in cams}
    if len(shapes) != 1:
        raise ValueError(f"cameras differ in image size: {shapes}")
    n_eyes, n_cols = eyes.valid.shape
    dirs = eyes.dirs.reshape(-1, 3)
    valid = eyes.valid.ravel()
    a = _assign(cams, dirs, prm)
    a[~valid] = 0.0

    k0 = kernel_full_mass(prm.sigma_rad, prm.kernel_sigmas)
    mats, total = _kernel_masses(cams, dirs, a, prm, use_mask=True)
    any_mask = any(c.body_mask is not None and c.mask().any() for c in cams)
    total_unmasked = _kernel_masses(cams, dirs, a, prm, use_mask=False)[1] if any_mask else total
    coverage = total / k0
    covered = valid & (coverage >= prm.min_coverage) & (total > 0)
    scale = np.where(covered, 1.0 / np.where(total > 0, total, 1.0), 0.0)
    W = {}
    for cam, m in zip(cams, mats, strict=True):
        w = sp.diags(scale) @ m.tocsr()
        w = sp.csr_matrix(w)
        w.eliminate_zeros()
        w.sort_indices()
        W[cam.cam_id] = w
    h, w_ = shapes.pop()
    return SamplerMatrix(
        W=W,
        covered=covered.reshape(n_eyes, n_cols),
        coverage=coverage.reshape(n_eyes, n_cols),
        coverage_unmasked=(total_unmasked / k0).reshape(n_eyes, n_cols),
        assignment=a.reshape(n_eyes, n_cols, len(cams)),
        cam_ids=tuple(c.cam_id for c in cams),
        image_shape=(h, w_),
        params=prm,
        calibration_sha256=calibration_sha256(cams),
        directions_sha256=eyes.sha256(),
        directions_source=eyes.source,
        meta={"eyes": list(EYES[:n_eyes]), "k0_sr": k0},
    )


def coverage_at(probe_dirs: np.ndarray, params: SamplerParams | None = None) -> np.ndarray:
    """Coverage fraction (kernel mass / K0, no body mask) a column would have at each probe direction."""
    cams = base_cameras()
    prm = params if params is not None else SamplerParams()
    dirs = np.asarray(probe_dirs, dtype=np.float64).reshape(-1, 3)
    _, total = _kernel_masses(cams, dirs, _assign(cams, dirs, prm), prm, use_mask=False)
    return total / kernel_full_mass(prm.sigma_rad, prm.kernel_sigmas)


DERIVED_DIR = Path(__file__).resolve().parents[3] / "data" / "derived" / "eye_sampler"


def cached_sampler(
    cameras: tuple[FisheyeCamera, ...] | None = None,
    directions: EyeDirections | None = None,
    params: SamplerParams | None = None,
) -> SamplerMatrix:
    """Build once per (calibration, directions, params) and cache under data/derived/eye_sampler/<key>/."""
    cams = cameras if cameras is not None else base_cameras()
    eyes = directions if directions is not None else default_directions()
    prm = params if params is not None else SamplerParams()
    key = hashlib.sha256(
        json.dumps(
            {"c": calibration_sha256(cams), "d": eyes.sha256(), "p": prm.as_dict()}, sort_keys=True
        ).encode()
    ).hexdigest()[:16]
    target = DERIVED_DIR / key
    if (target / "W.json").exists():
        return SamplerMatrix.load(target)
    sm = build_sampler(cams, eyes, prm)
    sm.save(target)
    return sm
