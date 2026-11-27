"""DINOv2-small features on the eye lattice, projected to N_DN dimensions (docs/05 section 6.6, docs/04
section 1.6).

Per camera, the sampler's 240 x 150 RGB frame (values in [0, 1]) is edge-padded to 245 x 154, upsampled
twice (490 x 308, 35 x 22 patches of 7 sampler pixels) [design], ImageNet-normalised and run through the
frozen ViT-S/14. The patch-token map is interpolated bilinearly back to the sampler pixels and sampled at
the 1,442 column directions with the sampler's W (docs/05 section 2.3); uncovered columns take 0. The
(1,442 x 384) values are projected to N_DN by one seeded Gaussian matrix (variance 1/D), generated in
row chunks of one stream so it never has to be held whole; feed a few hundred frames per call. The backbone
is ``vit.load()``. The readout is RO-lin's ridge: fit and predict below take the projected features.
"""

from __future__ import annotations

import zlib

import numpy as np
import torch

from baselines.common import N_DN, tune
from baselines.dinov2_features.vit import DIM
from flybrain.readout import ridge

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PAD = ((2, 2), (2, 3))  # (top, bottom), (left, right): 150 x 240 -> 154 x 245
UPSAMPLE = 2
CHUNK = 1 << 14  # projection rows per generated chunk; part of the matrix's definition
SEED = 0


@torch.no_grad()
def pixel_features(model, frames: np.ndarray) -> np.ndarray:
    """(n, 3, 150, 240) RGB frames -> (n, 384, 150, 240) patch features at sampler pixels."""
    (t, b), (lft, r) = PAD
    x = torch.as_tensor(frames, dtype=torch.float32)
    h, w = x.shape[-2:]
    x = torch.nn.functional.pad(x, (lft, r, t, b), mode="replicate")
    x = torch.nn.functional.interpolate(x, scale_factor=UPSAMPLE, mode="bilinear")
    x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    f = model(x).permute(0, 3, 1, 2)
    f = torch.nn.functional.interpolate(f, size=(h + t + b, w + lft + r), mode="bilinear")
    return f[..., t : t + h, lft : lft + w].numpy()


def column_features(model, sampler, frames: np.ndarray) -> np.ndarray:
    """(T, 4, 3, 150, 240) frames in sampler camera order -> (T, n_eyes * 721, 384) column features."""
    out = np.zeros((len(frames), sampler.n_eyes * sampler.n_columns, DIM), np.float32)
    for j, k in enumerate(sampler.cam_ids):
        if sampler.W[k].nnz:
            f = pixel_features(model, frames[:, j]).reshape(len(frames), DIM, -1)
            out += np.stack([(sampler.W[k] @ fi.T) for fi in f])
    out[:, ~sampler.covered.ravel()] = 0.0
    return out


def project(z: np.ndarray, n_out: int = N_DN) -> np.ndarray:
    """(T, D) -> (T, n_out) by the seeded Gaussian matrix with variance 1/D."""
    z = z.reshape(len(z), -1)
    rng = np.random.default_rng([SEED, zlib.crc32(b"DINOv2")])
    out = np.zeros((len(z), n_out))
    for i in range(0, z.shape[1], CHUNK):
        m = rng.standard_normal((min(CHUNK, z.shape[1] - i), n_out))
        out += z[:, i : i + len(m)] @ m
    return out / np.sqrt(z.shape[1])


def fit(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict:
    """RO-lin on projected features: lambda by inner CV, then the fit on all given samples."""
    y = y.reshape(len(y), -1)
    config, lam = tune([None], lambda c, tr: x, y, blocks)
    return {"config": config, "lam": lam, "ridge": ridge.fit(x, y, lam)}


def predict(model: dict, x: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """W'x + b."""
    return ridge.predict(model["ridge"], x)
