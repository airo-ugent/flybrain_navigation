"""Leaky echo state network on the full N6 vector (docs/04 section 1.6; docs/06 section 2.1).

x(t) = (1 - a) x(t-1) + a tanh(rho W x(t-1) + c W_in z(t)), from x = 0 at each scene-block start, with z the
input standardised on the training samples (on each inner training fold while tuning), W dense Gaussian at
spectral radius 1 and W_in Gaussian with variance 1/n_in (both seeded), so every unit's input has variance
about c². The ridge readout of flybrain/readout/ridge.py reads the states. Hyperparameters: 16 registered
configurations, the evaluation budget of every other tuned substrate (docs/04 section 1.6), chosen by
inner CV.
"""

from __future__ import annotations

import itertools
import zlib

import numpy as np

from baselines.common import N_DN, block_order, tune
from flybrain.readout import ridge

# (leak a, spectral radius rho, input scale c) [design]
GRID = tuple(itertools.product((0.1, 0.3, 0.6, 1.0), (0.8, 0.99), (0.1, 1.0)))
SEED = 0


def weights(n_in: int, n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """(W at spectral radius 1, W_in of shape (n_in, n))."""
    rng = np.random.default_rng([seed, zlib.crc32(b"ESN")])
    w = rng.standard_normal((n, n))
    w /= np.abs(np.linalg.eigvals(w)).max()
    return w, rng.standard_normal((n_in, n)) / np.sqrt(n_in)


def states(drive: np.ndarray, blocks: np.ndarray, w: np.ndarray, leak: float, rho: float) -> np.ndarray:
    """Reservoir states (T, n) for input drive c W_in z (T, n), all blocks stepped together."""
    idx = block_order(blocks)
    out = np.empty_like(drive)
    x = np.zeros((len(idx), w.shape[0]))
    wt = rho * w.T
    for t in range(max(map(len, idx))):
        live = [i for i, ix in enumerate(idx) if len(ix) > t]
        rows = [idx[i][t] for i in live]
        x[live] = (1 - leak) * x[live] + leak * np.tanh(x[live] @ wt + drive[rows])
        out[rows] = x[live]
    return out


def standardiser(x: np.ndarray) -> dict:
    """Mean and SD (1 where constant) of the input samples x."""
    sd = x.std(0)
    return {"mu": x.mean(0), "sd": np.where(sd > 0, sd, 1.0)}


def _drive(model: dict, x: np.ndarray) -> np.ndarray:
    """W_in z without materialising the standardised input."""
    w_in = model["w_in"] / model["sd"][:, None]
    return x @ w_in - model["mu"] @ w_in


def fit(x: np.ndarray, y: np.ndarray, blocks: np.ndarray, n_units: int = N_DN) -> dict:
    """Tune (a, rho, c) and lambda by inner CV, then fit the readout on all given samples."""
    y = y.reshape(len(y), -1)
    w, w_in = weights(x.shape[1], n_units)

    drives = {}  # per training mask: one drive serves every configuration

    def feats(c, train):
        key = train.tobytes()
        if key not in drives:
            drives[key] = _drive(standardiser(x[train]) | {"w_in": w_in}, x)
        return states(c[2] * drives[key], blocks, w, c[0], c[1])

    config, lam = tune(GRID, feats, y, blocks)
    model = standardiser(x) | {"w": w, "w_in": w_in}
    every = np.ones(len(x), bool)
    return model | {"config": config, "lam": lam, "ridge": ridge.fit(feats(config, every), y, lam)}


def predict(model: dict, x: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Readout of the reservoir run on x, restarting at each block."""
    a, rho, c = model["config"]
    return ridge.predict(model["ridge"], states(c * _drive(model, x), blocks, model["w"], a, rho))
