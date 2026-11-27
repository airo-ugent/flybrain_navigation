"""Shared pieces of the baselines: tuning and evaluation of the reference substrates on the RO-lin ridge
(flybrain/readout/ridge.py), and the GRU baselines' size rule and observation (docs/05 6.4, 6.6).

A model module offers ``fit(x, y, blocks) -> model`` and ``predict(model, x, blocks) -> y_hat``; blocks are
the scene-block ids, needed at prediction because the temporal models restart within each block. ``fit``
chooses its registered configuration and lambda by the inner scene-block folds of the readout, with every
fitted statistic (standardiser, PCA) refitted on each inner training fold, so ``nested_cv`` here is the
readout's nested CV with the tuning fully inside every outer fold.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable

import numpy as np

from flybrain.readout.ridge import INNER, LAMBDAS, OUTER, block_folds, held_out_errors, r2

N_DN = 1316  # DN pool of the frozen input map 68d9cf1e77830221 (docs/decisions/wp3-input-map-freeze.md)
TARGETS = {"matched": 2 * (N_DN + 1), "standard": 1_000_000}  # RO-lin's 2(N_DN + 1); "about one million"
PER_EYE, N_GOAL = 32, 6  # sectors per eye [design]; f_c (3) and the measured twist (3)
N_SECTORS = 2 * PER_EYE
SENSORS = ("lum", "fv", "vpn")  # docs/05 6.6 GRU arm, its front-end variant, the VPN-currents control
STAND_INS = (
    "Poisson background 2 Hz at gain 0.06875 mV",
    "band 0.5 to 5 Hz",
    "g_fe 0.05 (30 Hz target)",
    "ties_fixed",
    "no synapse threshold",
    "histamine excitatory",
    "s = 1",
    "units off",
    "N3c as the type-level rung",
    "teacher at 1,024 samples with the 0.9 bar",
    "g_hat zeroed where its out-of-fold R² <= 0",
    "HM-c coupling-preserving saturation, kappa_c 0.25 m",
    "linear law as u_goal (lambda 1e-4)",
    "command delay 20 ms",
    "all-visible body masks",
    "zero arm pose",
    "placeholder field set (failure time only)",
    "walking speeds 0.8 to 1.5 m/s",
    "64 spp",
    "GPU engine step with rate-level parity",
    "16-room batch 20261009T083448Z, its caches and stored teacher labels as training material",
    "closed-loop bundle 12939da8702f1ac1 and the sprint 10 runs as the closed-loop reference",
)  # the PI's open decisions in force for every baseline run (smokes)


def tune(configs: Iterable, features: Callable, y: np.ndarray, blocks: np.ndarray) -> tuple[object, float]:
    """(config, lambda) with the least summed inner held-out ridge error; ties keep the earlier config and
    the larger lambda. ``features(config, train)`` gives the (T, D) features of these samples with its
    fitted statistics taken from the samples in the mask ``train`` only."""
    folds = block_folds(blocks, INNER)
    best = (np.inf, None, None)
    for c in configs:
        err = 0.0
        for f in np.unique(folds):
            tr = folds != f
            x = features(c, tr)
            err = err + held_out_errors(x[tr], y[tr], x[~tr], y[~tr], LAMBDAS).sum(1)
        j = len(err) - 1 - int(np.argmin(err[::-1]))
        if err[j] < best[0]:
            best = (err[j], c, float(LAMBDAS[j]))
    return best[1], best[2]


def block_order(blocks: np.ndarray) -> list[np.ndarray]:
    """Sample indices of each scene block, in time (array) order."""
    return [np.flatnonzero(blocks == b) for b in np.unique(blocks)]


def nested_cv(model, x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict:
    """Pooled outer-fold predictions of y by a model module; returns pred, r2 per output and I (mean)."""
    y = y.reshape(len(y), -1)
    outer = block_folds(blocks, OUTER)
    pred = np.empty_like(y, dtype=np.float64)
    fits = []
    for f in range(OUTER):
        tr, te = outer != f, outer == f
        m = model.fit(x[tr], y[tr], blocks[tr])
        pred[te] = model.predict(m, x[te], blocks[te])
        fits.append({"config": m["config"], "lam": m["lam"]})
    scores = r2(y, pred)
    return {"pred": pred, "fits": fits, "r2": scores, "I": float(scores.mean())}


def gru_params(n_in: int, hidden: int, log_sd: bool = False) -> int:
    """Trainable parameters of a GRU policy: one GRU layer (torch's two bias vectors per gate), the linear
    head to (v_x, omega) and, for PPO's Gaussian actor, its two log-SDs."""
    return 3 * (hidden * n_in + hidden**2 + 2 * hidden) + 2 * hidden + 2 + 2 * log_sd


def gru_hidden(n_in: int, size: str, log_sd: bool = False) -> int:
    """Hidden units whose trainable count is nearest to TARGETS[size] (ties to the smaller)."""
    return min(range(1, 4097), key=lambda h: (abs(gru_params(n_in, h, log_sd) - TARGETS[size]), h))


def gru_inputs(n_sensor: int, size: str) -> int:
    """GRU input width: the sensor (projected to N_SECTORS at matched size when wider) plus f_c and twist."""
    return (min(n_sensor, N_SECTORS) if size == "matched" else n_sensor) + N_GOAL


def gru_size(n_sensor: int, size: str, log_sd: bool = False) -> tuple[int, int, int]:
    """The size rule of every GRU policy (IL-GRU, PPO-GRU, the H4 design table; docs/05 6.4): (input
    width, hidden units, trainable parameters) on an ``n_sensor``-wide sensor. At matched size a sensor
    wider than N_SECTORS is projected to N_SECTORS, so the input width is below n_sensor + N_GOAL exactly
    when the policy projects; the hidden units give the count nearest to TARGETS[size], PPO's log-SD
    counted if ``log_sd``."""
    n_in = gru_inputs(n_sensor, size)
    h = gru_hidden(n_in, size, log_sd)
    return n_in, h, gru_params(n_in, h, log_sd)


def projection(n_in: int, seed: int, tag: str) -> np.ndarray:
    """Fixed (N_SECTORS, n_in) Gaussian matrix with variance 1/n_in, seeded by ``seed`` and ``tag``."""
    rng = np.random.default_rng([seed, zlib.crc32(tag.encode())])
    return (rng.standard_normal((N_SECTORS, n_in)) / np.sqrt(n_in)).astype(np.float32)


def sectors(azimuth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(2, 721, PER_EYE) averaging weights: each eye's valid columns sorted by azimuth in equal-count bins."""
    s = np.zeros((*azimuth.shape, PER_EYE), np.float32)
    for e in range(2):
        cols = np.flatnonzero(valid[e])
        for j, part in enumerate(np.array_split(cols[np.argsort(azimuth[e, cols], kind="stable")], PER_EYE)):
            s[e, part, j] = 1.0 / len(part)
    return s


def pool(activity: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(..., 2, n_types, 721) flyvis voltages -> (..., 2 * n_types * PER_EYE) sector means of max(V, 0)."""
    f = np.nan_to_num(np.maximum(np.asarray(activity, np.float32), 0.0))
    return np.stack([f[..., e, :, :] @ s[e] for e in range(2)], -3).reshape(*f.shape[:-3], -1)


def sensor(kind: str, size: str, frame: dict, s: np.ndarray) -> np.ndarray:
    """The GRU's sensor input of one or more frames; ``frame`` holds the front end's "columns" (adapted
    column luminance, (..., 2, 721)), "activity" (flyvis, (..., 2, types, 721)) and "currents" (VPN).
    lum: the normalised column luminance, sector means at matched size, every column at standard size
    (docs/05 6.6); fv: pooled flyvis outputs in the same sectors; vpn: the VPN currents [extra control]."""
    if kind == "lum":
        c = np.asarray(frame["columns"], np.float32)
        if size == "matched":
            c = np.stack([c[..., e, :] @ s[e] for e in range(2)], -2)
        return c.reshape(*c.shape[:-2], -1)
    if kind == "fv":
        return pool(frame["activity"], s)
    if kind == "vpn":
        return np.asarray(frame["currents"], np.float32)
    raise ValueError(f"sensor {kind!r}: one of {SENSORS}")


def observation(sensor: np.ndarray, f_c: np.ndarray, twist: np.ndarray) -> np.ndarray:
    """The GRU's observation row(s) (docs/05 6.6, RE0): sensor, f_c, the measured twist (v_x, v_y, omega)."""
    return np.concatenate([sensor, f_c, twist], -1).astype(np.float32)
