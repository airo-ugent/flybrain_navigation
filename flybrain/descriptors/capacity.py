"""Memory and information processing capacity [@dambre2012information] of states driven by a scalar input.

The input u is i.i.d. uniform on [-1, 1]. A target is a product of Legendre polynomials of delayed inputs,
prod P_e(u(t - k)) over its terms (k, e), each scaled to unit variance under u. The capacity of states x
for target y is 1 - min_w <(y - x w)^2> / <y^2> (both centred); the memory capacity is the sum over the
degree-1 targets u(t - k).
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.polynomial import legendre
from scipy.stats import beta

from flybrain.readout.features import standardiser
from flybrain.readout.ridge import INNER, LAMBDAS, OUTER, block_folds, held_out_errors, r2, ridge_path

Term = tuple[int, int]  # (delay in samples, Legendre degree)


def spread(degree: int, lo: int, hi: int) -> Iterator[tuple[Term, ...]]:
    """Every way to place total ``degree`` on distinct delays in [lo, hi), as terms by ascending delay."""
    if degree == 0:
        yield ()
        return
    for k in range(lo, hi):
        for e in range(1, degree + 1):
            for rest in spread(degree - e, k + 1, hi):
                yield ((k, e), *rest)


def basis(degree: int, delay: int) -> list[tuple[Term, ...]]:
    """Every target of total ``degree`` whose largest delay is ``delay``."""
    return [(*rest, (delay, e)) for e in range(1, degree + 1) for rest in spread(degree - e, 0, delay)]


def targets(u: np.ndarray, terms: list[tuple[Term, ...]], start: int, stop: int) -> np.ndarray:
    """Target values at samples start..stop-1, one column per entry of ``terms`` (negative delays: future)."""
    top = max((e for t in terms for _, e in t), default=0)
    p = [np.sqrt(2 * e + 1) * legendre.legval(u, np.eye(e + 1)[e]) for e in range(top + 1)]
    y = np.ones((stop - start, len(terms)))
    for j, t in enumerate(terms):
        for k, e in t:
            y[:, j] *= p[e][start - k : stop - k]
    return y


def capacity_cv(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Held-out capacity per target column: max(0, R²) of nested-CV ridge predictions from x.

    The folds and the lambda grid are RO-lin's (flybrain.readout.ridge), lambda chosen per target by the
    inner folds (ties to the larger). For short runs with more state columns than samples.
    """
    outer = block_folds(blocks, OUTER)
    pred = np.empty_like(y)
    for f in range(OUTER):
        tr, te = outer != f, outer == f
        inner = block_folds(blocks[tr], INNER)
        xt, yt = x[tr], y[tr]
        err = sum(held_out_errors(xt[inner != g], yt[inner != g], xt[inner == g], yt[inner == g], LAMBDAS)
                  for g in range(INNER))  # fmt: skip
        best = len(LAMBDAS) - 1 - np.argmin(err[::-1], axis=0)
        mu, sd = standardiser(x[tr])
        z = (x[te] - mu) / sd
        for i, (w, b) in enumerate(ridge_path((x[tr] - mu) / sd, y[tr], LAMBDAS)):
            cols = np.flatnonzero(best == i)
            pred[np.ix_(te, cols)] = z @ w[:, cols] + b[cols]
    return np.maximum(r2(y, pred), 0.0)


def state_basis(x: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Orthonormal basis of the centred, standardised states (singular values above tol x the largest)."""
    mu, sd = standardiser(x)
    q, s, _ = np.linalg.svd((x - mu) / sd, full_matrices=False)
    return q[:, s > tol * s[0]]


def capacity_projection(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Training-set capacity per target column of states with orthonormal basis q (Dambre's estimator)."""
    y = y - y.mean(0)
    return ((q.T @ y) ** 2).sum(0) / (y**2).sum(0)


def threshold(n_samples: int, rank: int, p: float) -> float:
    """Capacity a target independent of the states exceeds with probability p: Beta(r/2, (T - r)/2)."""
    return float(beta.ppf(1.0 - p, rank / 2, (n_samples - rank) / 2))


def ipc(x: np.ndarray, u: np.ndarray, start: int, max_delays: list[int], p: float, patience: int) -> dict:
    """Information processing capacity of states x (rows = samples start.. of u) by degree.

    Degree d = 1, 2, ... (``max_delays[d - 1]`` the largest delay tried): the largest delay grows from 0
    until ``patience`` delays in a row add no capacity above the threshold; the degrees stop at the first
    one without capacity, else at the end of ``max_delays`` (``stopped``: "empty_degree" or "degree_cap";
    with "degree_cap" the total is a lower bound). Capacities below the threshold count as zero (Dambre's
    finite-sample rule).
    """
    q = state_basis(x)
    n, r = q.shape
    thr = threshold(n, r, p)
    rows, by_degree = [], {}
    for d, dmax in enumerate(max_delays, start=1):
        quiet, total = 0, 0.0
        for k in range(min(dmax, start) + 1):
            terms = basis(d, k)
            c = np.concatenate(
                [
                    capacity_projection(q, targets(u, terms[i : i + 1000], start, start + n))
                    for i in range(0, len(terms), 1000)
                ]
            )
            found = float(np.where(c >= thr, c, 0.0).sum())
            rows.append({"degree": d, "delay": k, "targets": len(terms), "capacity": found})
            total += found
            quiet = quiet + 1 if found == 0 else 0
            if quiet == patience:
                break
        rows[-1]["stopped"] = "patience" if quiet == patience else "max_delay"
        by_degree[d] = total
        if total == 0:
            break
    return {
        "rank": r,
        "samples": n,
        "threshold": thr,
        "total": sum(by_degree.values()),
        "by_degree": by_degree,
        "stopped": "empty_degree" if total == 0 else "degree_cap",
        "rows": rows,
    }
