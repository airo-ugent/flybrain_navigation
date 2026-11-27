"""Shared goal controller (docs/05 sections 5.2, 6.3 and 6.4; docs/04 section 1.6).

u_goal = y_free + g_hat(f_c), or the twist-free linear law on (sin phi_c, cos phi_c, min(d_c, 2.5 m), 1)
in its place; the command is u_goal + W'x + b with 2(N_DN + 1) trained parameters under HM-c. g_hat is
gradient-boosted trees of e = y - y_free on f_c, cross-fitted once over scene-block folds and frozen.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from flybrain.readout.ridge import OUTER, block_folds, ridge_path

D_CAP = 2.5  # m


def goal_features(phi_c: np.ndarray, d_c: np.ndarray) -> np.ndarray:
    """f_c = (sin phi_c, cos phi_c, min(d_c, 2.5 m)), shape (T, 3)."""
    return np.column_stack([np.sin(phi_c), np.cos(phi_c), np.minimum(d_c, D_CAP)])


def fit_linear_law(f: np.ndarray, y_free: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Twist-free linear law: ridge of y_free (T, 2) on f_c and a constant; returns (A, c)."""
    ((a, c),) = ridge_path(f, y_free, [lam])
    return a, c


def linear_law(law: tuple[np.ndarray, np.ndarray], f: np.ndarray) -> np.ndarray:
    """The linear law's command f_c A + c."""
    return f @ law[0] + law[1]


def fit_g_hat(f: np.ndarray, e: np.ndarray, blocks: np.ndarray) -> tuple[np.ndarray, list]:
    """Cross-fitted g_hat: out-of-fold predictions of e (T, n_out) on teacher data, and the fold models.

    One HistGradientBoostingRegressor per output and fold at scikit-learn defaults (random_state 0).
    """
    e = e.reshape(len(e), -1)
    folds = block_folds(blocks, OUTER)
    oof = np.empty_like(e, dtype=np.float64)
    models = []
    for k in range(OUTER):
        tr = folds != k
        fold = [HistGradientBoostingRegressor(random_state=0).fit(f[tr], ej[tr]) for ej in e.T]
        oof[~tr] = np.column_stack([m.predict(f[~tr]) for m in fold])
        models.append(fold)
    return oof, models


def g_hat(models: list, f: np.ndarray) -> np.ndarray:
    """Frozen g_hat on new data: the mean of the fold models."""
    return np.mean([np.column_stack([m.predict(f) for m in fold]) for fold in models], axis=0)


def e_perp(y: np.ndarray, y_free: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The H1 target e_perp = y - y_free - g_hat(f_c) = y - u_goal."""
    return y - y_free - g


def command(u_goal: np.ndarray, x: np.ndarray, w: np.ndarray, b: np.ndarray, kappa_c: float) -> np.ndarray:
    """(v_x, v_y, omega) = u_goal + W'x + b in (v_x, omega), with v_y = kappa_c omega (HM-c)."""
    vx, om = (u_goal + x @ w + b).T
    return np.column_stack([vx, kappa_c * om, om])


def law_of(bundle: Path) -> tuple[tuple[np.ndarray, np.ndarray], str]:
    """A closed-loop bundle's linear law (A, c) and its law.npz SHA-256, checked against bundle.yaml."""
    import yaml

    from flybrain.connectome.sources import sha256_file

    sha = yaml.safe_load((bundle / "bundle.yaml").read_text())["files"]["law.npz"]
    if sha256_file(bundle / "law.npz") != sha:
        raise ValueError(f"{bundle}/law.npz: SHA-256 differs from bundle.yaml")
    with np.load(bundle / "law.npz") as z:
        return (z["A"], z["c"]), sha


def n_params(n_dn: int) -> int:
    """Trained navigation parameters under HM-c: 2(N_DN + 1)."""
    return 2 * (n_dn + 1)
