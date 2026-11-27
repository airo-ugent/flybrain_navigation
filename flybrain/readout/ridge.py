"""RO-lin: ridge from standardised DN-pool features to e_perp with nested, scene-blocked CV, and the
information retained I (docs/05 section 6.4 "DN path"; docs/04 sections 1.3, 1.8 and E3 step 1).

Folds are a function of the scene-block ids only, so every instance gets the same folds. The bias is not
penalised; one lambda per outer fold serves both outputs (v_x and omega).
"""

from __future__ import annotations

import numpy as np

from flybrain.readout.features import standardiser

LAMBDAS = np.logspace(-4, 4, 17)
OUTER, INNER = 5, 4


def block_folds(blocks: np.ndarray, k: int) -> np.ndarray:
    """Fold index per sample: sorted unique block ids dealt round-robin to k folds."""
    _, inv = np.unique(blocks, return_inverse=True)
    return inv % k


def r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Unclipped R² per output column."""
    y, pred = np.atleast_2d(y.T).T, np.atleast_2d(pred.T).T
    return 1.0 - ((y - pred) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def ridge_path(x: np.ndarray, y: np.ndarray, lambdas) -> list[tuple[np.ndarray, np.ndarray]]:
    """(W, b) per lambda for min ||y - xW - b||² + lambda ||W||² (the bias unpenalised)."""
    mx, my = x.mean(0), y.mean(0)
    xc = x - mx
    e, v = np.linalg.eigh(xc.T @ xc)
    proj = v.T @ (xc.T @ (y - my))
    ws = [v @ (proj / (e + lam)[:, None]) for lam in lambdas]
    return [(w, my - mx @ w) for w in ws]


def fit(x: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Standardise x on these samples and fit ridge at lam; returns mu, sd, W, b."""
    mu, sd = standardiser(x)
    ((w, b),) = ridge_path((x - mu) / sd, y, [lam])
    return {"mu": mu, "sd": sd, "W": w, "b": b}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    """W'x + b on standardised x."""
    return ((x - model["mu"]) / model["sd"]) @ model["W"] + model["b"]


def held_out_errors(xtr, ytr, xte, yte, lambdas) -> np.ndarray:
    """Squared held-out error (n_lambda, n_out) of ridge fits on xtr, standardised on xtr, scored on xte."""
    mu, sd = standardiser(xtr)
    zte = (xte - mu) / sd
    return np.array([((yte - zte @ w - b) ** 2).sum(0) for w, b in ridge_path((xtr - mu) / sd, ytr, lambdas)])


def path_errors(x, y, folds, lambdas) -> np.ndarray:
    """Summed squared held-out error per lambda over the given folds (all outputs)."""
    return sum(
        held_out_errors(x[folds != f], y[folds != f], x[folds == f], y[folds == f], lambdas).sum(1)
        for f in np.unique(folds)
    )


def refit(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict:
    """RO-lin on all blocks: lambda by the inner rule of nested_cv (block folds, ties to the larger), then
    one fit; returns mu, sd, W, b and lam."""
    err = path_errors(x, y, block_folds(blocks, INNER), LAMBDAS)
    lam = LAMBDAS[len(err) - 1 - np.argmin(err[::-1])]
    return {**fit(x, y, lam), "lam": np.float64(lam)}


def nested_cv(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict:
    """Pooled outer-fold predictions of y (T, n_out) from x (T, N); lambda per outer fold by inner CV.

    Returns pred, lam (per outer fold), r2 (per output) and I (mean over outputs). Ties in inner error go
    to the larger lambda.
    """
    y = y.reshape(len(y), -1)
    outer = block_folds(blocks, OUTER)
    pred = np.empty_like(y, dtype=np.float64)
    lams = []
    for f in range(OUTER):
        tr, te = outer != f, outer == f
        err = path_errors(x[tr], y[tr], block_folds(blocks[tr], INNER), LAMBDAS)
        lam = LAMBDAS[len(err) - 1 - np.argmin(err[::-1])]
        pred[te] = predict(fit(x[tr], y[tr], lam), x[te])
        lams.append(float(lam))
    scores = r2(y, pred)
    return {"pred": pred, "lam": lams, "r2": scores, "I": float(scores.mean())}


def information_retained(x: np.ndarray, e_perp: np.ndarray, blocks: np.ndarray) -> float:
    """I: unclipped R² of nested-CV ridge predictions of e_perp from DN features, mean over outputs."""
    return nested_cv(x, e_perp, blocks)["I"]
