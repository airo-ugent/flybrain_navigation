"""Leak checks of docs/04 section 1.9 item 7 (docs/06 section 6), on DN-state matrices and labels.

(a) Pipeline: the refit DN-pool R² on e_perp under T4.4 (all cameras grey) stays below 0.01 for the
connectome and every rung median, else Stage 1 is blocked. (b) Goal leak: the R² of the goal features f_c
decoded from nominal DN states; where the connectome's exceeds a rung median by more than Delta, f gains the
registered nonlinear basis in bearing and distance and the test runs once more; a second failure makes H1
against that rung goal-confounded (class 5, unresolved). (c) Ego-motion correction: I - I_ego per instance
is the H1 statistic, the uncorrected I a secondary. Every R² is the nested, scene-blocked RO-lin R²
(flybrain.readout.ridge), mean over outputs. No function takes an argument that identifies the connectome
(docs/06 principle 6): the caller passes its value s0 and the rung instances' values.
"""

from __future__ import annotations

import numpy as np

from flybrain.readout.goal import D_CAP, fit_g_hat, goal_features
from flybrain.readout.ridge import information_retained, r2

PIPELINE_MAX = 0.01
HARMONICS = (2, 3)  # the first order is f_c itself
BUMP_M = 0.5  # spacing and width of the distance bumps [design]


def extended_goal_features(phi_c: np.ndarray, d_c: np.ndarray) -> np.ndarray:
    """f_c with the registered basis: harmonics of phi_c to third order and Gaussian bumps in d_c at 0.5 m
    spacing from 0 to 2.5 m (width 0.5 m); shape (T, 3 + 4 + 6)."""
    harm = [g(k * phi_c) for k in HARMONICS for g in (np.sin, np.cos)]
    centres = np.arange(0.0, D_CAP + 1e-9, BUMP_M)
    bumps = np.exp(-0.5 * ((d_c[:, None] - centres) / BUMP_M) ** 2)
    return np.column_stack([goal_features(phi_c, d_c), *harm, bumps])


def goal_r2(x: np.ndarray, phi_c: np.ndarray, d_c: np.ndarray, blocks: np.ndarray, extended: bool) -> float:
    """R² of the goal features (f_c, or f_c with the basis) decoded from DN states x, mean over features."""
    f = extended_goal_features(phi_c, d_c) if extended else goal_features(phi_c, d_c)
    return information_retained(x, f, blocks)


def e_on_goal_r2(e: np.ndarray, phi_c: np.ndarray, d_c: np.ndarray, blocks: np.ndarray, extended: bool):
    """Out-of-fold R² of g_hat (e on the goal features), per output: the teacher-side goal share."""
    f = extended_goal_features(phi_c, d_c) if extended else goal_features(phi_c, d_c)
    return r2(e, fit_g_hat(f, e, blocks)[0])


def pipeline_check(s0: float, rungs: dict[str, np.ndarray]) -> dict:
    """(a): s0 and every rung median below 0.01, with the docs/06 verdict."""
    med = {k: float(np.median(v)) for k, v in rungs.items()}
    passed = bool(s0 < PIPELINE_MAX and all(m < PIPELINE_MAX for m in med.values()))
    verdict = "stays below 0.01" if passed else "at or above 0.01: Stage 1 is blocked"
    return {"s0": float(s0), "rung_medians": med, "threshold": PIPELINE_MAX, "passed": passed,
            "verdict": verdict}  # fmt: skip


def goal_leak(s0: float, rungs: dict[str, np.ndarray], delta: float) -> dict[str, bool]:
    """(b), one round: True for each rung whose median s0 exceeds by more than delta."""
    return {k: bool(s0 - np.median(v) > delta) for k, v in rungs.items()}


def goal_verdicts(first: dict[str, bool], second: dict[str, bool]) -> dict[str, str]:
    """(b) per rung from the two rounds (the second counts only where the first failed)."""
    out = {}
    for k, fail in first.items():
        if not fail:
            out[k] = "passes"
        elif not second[k]:
            out[k] = "passes once the goal basis gains the nonlinear basis"
        else:
            out[k] = (
                "goal-confounded (class 5, unresolved): the connectome's goal decoding exceeds the rung "
                "median by more than Delta with the extended basis"
            )
    return out
