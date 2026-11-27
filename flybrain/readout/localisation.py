"""Localisation readout (PI decision 24; Antonelo, Schrauwen and Stroobandt 2008): where the robot is, read
from the DN state history by the H1 readout's ridge, standardisation and nested scene-blocked CV
(flybrain/readout/ridge.py). A diagnostic beside H1, never a gate; definitions in
docs/decisions/wp3-localisation-readout.md.

Targets [design]: the route progress s (m, the logged ``progress`` stream) and its fraction of the route,
scored by held-out R²; classes (``class_accuracy``): the room (the logged floor plan) and the route quintile
of s / L (PI decision 46), each a one-hot ridge with the argmax, scored by held-out accuracy against the
majority share, on the classes whose blocks fall in two or more outer folds. Inputs [design]: the state at the
lags LAGS (``window``) beside the current state alone (the no-memory baseline), on the same steps: those at
least max(LAGS) frames into their block. The clock control (elapsed time t, t², t³) is scored on those steps
with the same folds, and each input's R² is reported beside its gain over the clock (its R² minus the
clock's; PI decision 46).
"""

from __future__ import annotations

import hashlib

import numpy as np

from flybrain.readout.ridge import OUTER, block_folds, nested_cv

LAGS = (0, 25, 50, 100)  # frames of 20 ms: now, 0.5 s, 1 s and 2 s ago [design]
QUINTILES = 5  # route segments of s / L as classes (PI decision 46)


def kept(blocks: np.ndarray, m: int) -> np.ndarray:
    """Mask of the steps at least ``m`` steps into their block (blocks contiguous)."""
    keep = np.zeros(len(blocks), bool)
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        if np.any(np.diff(idx) != 1):
            raise ValueError(f"block {b} is not contiguous")
        keep[idx[m:]] = True
    return keep


def window(x: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Rows (x(t - l) for l in LAGS), side by side, of the steps ``kept(blocks, max(LAGS))``."""
    rows = np.flatnonzero(kept(blocks, max(LAGS)))
    return np.hstack([x[rows - lag] for lag in LAGS])


def pose_target(z) -> np.ndarray:
    """(T, 2) route progress s (m) and s over the route length, from an episode's streams."""
    s = np.asarray(z["progress"], np.float64)
    length = np.hypot(*np.diff(z["route"], axis=0).T).sum()
    return np.column_stack([s, s / length])


def quintile(frac) -> np.ndarray:
    """The route quintile (0 to QUINTILES - 1) of each fraction s / L; s = L falls in the last."""
    return np.clip(np.floor(np.asarray(frac, float) * QUINTILES), 0, QUINTILES - 1).astype(int)


def clock(t) -> np.ndarray:
    """The clock control's inputs: elapsed time t (s) and its square and cube, (T, 3)."""
    t = np.asarray(t, np.float64)
    return np.column_stack([t, t**2, t**3])


def room_key(z) -> str:
    """The room an episode ran in: a hash of its logged floor plan (floor_rects, floor_bounds)."""
    plan = np.concatenate([np.ravel(z["floor_rects"]), np.ravel(z["floor_bounds"])]).astype("<f8")
    return hashlib.sha256(plan.tobytes()).hexdigest()[:12]


def class_accuracy(x: np.ndarray, labels: np.ndarray, blocks: np.ndarray) -> dict | None:
    """Held-out accuracy of a class (the room, the route quintile) from x on the classes whose blocks fall in
    two or more outer folds of the scored blocks (ridge.block_folds; a class in one fold is never in training
    when it is held out, and dropping a class re-deals the folds, hence the loop); None when fewer than two
    such classes remain."""
    classes = np.unique(labels)
    while True:
        use = np.isin(labels, classes)
        folds = block_folds(blocks[use], OUTER)
        spread = classes[[len(np.unique(folds[labels[use] == c])) >= 2 for c in classes]]
        if len(spread) == len(classes):
            break
        classes = spread
    if len(classes) < 2:
        return None
    label = np.searchsorted(classes, labels[use])
    pred = nested_cv(x[use], np.eye(len(classes))[label], blocks[use])["pred"]
    return {"accuracy": float((pred.argmax(1) == label).mean()),
            "chance": float(np.bincount(label).max() / len(label)),
            "classes": len(classes), "blocks": len(np.unique(blocks[use]))}  # fmt: skip


def scores(x: np.ndarray, target: np.ndarray, classes: dict, blocks: np.ndarray, t: np.ndarray) -> dict:
    """Held-out R² per target column and the accuracy of each class (``classes``: name -> label per step),
    from the window of states, the current state alone and the clock (``clock`` of the elapsed time t), on
    the same steps and folds; the window's and the current state's gain over the clock (R² minus the
    clock's, per target column)."""
    keep = kept(blocks, max(LAGS))
    out = {}
    for name, xs in (("window", window(x, blocks)), ("now", x[keep]), ("clock", clock(t)[keep])):
        out[name] = {"r2": nested_cv(xs, target[keep], blocks[keep])["r2"].tolist()}
        out[name] |= {c: class_accuracy(xs, lab[keep], blocks[keep]) for c, lab in classes.items()}
    for name in ("window", "now"):
        out[name]["gain_over_clock"] = (np.array(out[name]["r2"]) - out["clock"]["r2"]).tolist()
    return out
