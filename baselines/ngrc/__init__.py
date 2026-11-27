"""Next-generation reservoir computing (NG-RC) on the 64 leading principal components of the N6 vector
(docs/04 section 1.6; Gauthier et al. 2021).

Features: the linear part L(t) = [z(t), z(t - s), ..., z(t - (k - 1) s)] of the whitened principal
components z, delays taken within the scene block (the block's first sample stands in before its start),
and every unique quadratic monomial of L; the constant is the readout's unpenalised bias. PCA (centred,
not scaled, whitened scores) is fitted on the training samples and the scores are clipped to +/- CLIP:
a trailing component can have a hundred times its training SD on a held-out block, and the monomials
would square that. The features are then standardised on the training samples. (k, s) is chosen with
lambda by inner CV, PCA and standardiser refitted on each inner training fold.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from baselines.common import block_order, tune
from flybrain.readout import ridge

N_PC = 64
CLIP = 5.0  # whitened score bound (training SDs) [design]
GRID = ((1, 1), (2, 1), (2, 5), (2, 25))  # (delays k, stride s in samples) [design]


def nvar(z: np.ndarray, blocks: np.ndarray, k: int, s: int) -> np.ndarray:
    """[L, unique quadratic monomials of L] per sample, (T, D + D(D + 1)/2) with D = k z.shape[1]."""
    lin = np.empty((len(z), k * z.shape[1]))
    for ix in block_order(blocks):
        for j in range(k):
            lin[ix, j * z.shape[1] : (j + 1) * z.shape[1]] = z[ix[np.maximum(np.arange(len(ix)) - j * s, 0)]]
    iu = np.triu_indices(lin.shape[1])
    return np.hstack([lin, lin[:, iu[0]] * lin[:, iu[1]]])


def scores(pca: PCA, x: np.ndarray) -> np.ndarray:
    """Whitened principal-component scores, clipped to +/- CLIP."""
    return np.clip(pca.transform(x), -CLIP, CLIP)


def features(
    pca: PCA, x: np.ndarray, blocks: np.ndarray, config, train: np.ndarray
) -> tuple[np.ndarray, dict]:
    """NG-RC features of x standardised on the samples in ``train``, and that standardiser."""
    f = nvar(scores(pca, x), blocks, *config)
    sd = f[train].std(0)
    st = {"mu": f[train].mean(0), "sd": np.where(sd > 0, sd, 1.0)}
    return (f - st["mu"]) / st["sd"], st


def fit(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict:
    """PCA on these samples, then (k, s) and lambda by inner CV, then the readout on all given samples."""
    y = y.reshape(len(y), -1)
    pcas = {}  # per training mask: one PCA serves every configuration

    def pca_of(train):
        key = train.tobytes()
        if key not in pcas:
            n = min(N_PC, int(train.sum()), x.shape[1])
            pcas[key] = PCA(n, whiten=True, svd_solver="randomized", random_state=0).fit(x[train])
        return pcas[key]

    config, lam = tune(GRID, lambda c, tr: features(pca_of(tr), x, blocks, c, tr)[0], y, blocks)
    every = np.ones(len(x), bool)
    f, st = features(pca_of(every), x, blocks, config, every)
    return {"pca": pca_of(every), "st": st, "config": config, "lam": lam, "ridge": ridge.fit(f, y, lam)}


def predict(model: dict, x: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Readout of the NG-RC features of x."""
    f = nvar(scores(model["pca"], x), blocks, *model["config"])
    return ridge.predict(model["ridge"], (f - model["st"]["mu"]) / model["st"]["sd"])
