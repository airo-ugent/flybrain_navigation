"""Scoring of Shiu et al. 2024's tested predictions (docs/04 E1 "fraction reproduced on v783").

The predictions and their rule live in experiments/E1_engine_gate/shiu_predictions.yaml (schema
flybrain.config.ShiuPredictions); this module calls each change from paired per-trial rates.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from flybrain.config import Prediction


def call_change(
    test: np.ndarray,
    base: np.ndarray,
    alpha: float,
    up_hz: float = 0.0,
    down_ratio: float | None = None,
    down_hz: float | None = None,
) -> dict[str, Any]:
    """Direction of test against base over paired trials: two-sided sign test (ties dropped) and bounds."""
    from scipy.stats import binomtest

    d = np.asarray(test, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    n_up, n_down = int((d > 0).sum()), int((d < 0).sum())
    p = float(binomtest(n_up, n_up + n_down, 0.5).pvalue) if n_up + n_down else 1.0
    mt, mb = float(np.mean(test)), float(np.mean(base))
    call = "none"
    if p < alpha and n_up > n_down and mt - mb > up_hz:
        call = "up"
    elif (
        p < alpha
        and n_down > n_up
        and (down_ratio is None or mt <= down_ratio * mb)
        and (down_hz is None or mt <= down_hz)
    ):
        call = "down"
    return {"call": call, "p": p, "n_up": n_up, "n_down": n_down, "test_hz": mt, "base_hz": mb}


def score_predictions(
    preds: list[Prediction], rates: dict[tuple[str, str], np.ndarray], alpha: float
) -> list[dict[str, Any]]:
    """One row per prediction: the call, reproduced (call == expect) and agreement with Shiu's v630 call.

    ``rates`` maps (condition, readout set) to per-trial rates; a readout set with no neuron on v783 has no
    entry, cannot be called and counts as not reproduced.
    """
    rows = []
    for q in preds:
        row: dict[str, Any] = {
            "id": q.id,
            "claim": q.claim,
            "expect": q.expect,
            "shiu_v630_call": q.shiu_v630.call,
        }
        test, base = rates.get((q.condition, q.readout)), rates.get((q.baseline, q.base_readout))
        if test is None or base is None:
            row.update(call=None, reproduced=False, note="readout has no neuron in v783")
        else:
            row.update(call_change(test, base, alpha, q.up_hz, q.down_ratio, q.down_hz))
            row["reproduced"] = row["call"] == q.expect
            row["test_trials_hz"] = [float(x) for x in test]
            row["base_trials_hz"] = [float(x) for x in base]
        row["agrees_with_shiu_model"] = row["call"] == q.shiu_v630.call
        rows.append(row)
    return rows


def reproduced_by_expect(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Reproduced count and fraction per expected outcome (up, down, none) and over the directional rows
    (up or down): a silent engine reproduces every "none" row, so the gate fraction alone can hide it."""
    groups = {c: [r for r in rows if r["expect"] == c] for c in ("up", "down", "none")}
    groups["directional"] = groups["up"] + groups["down"]
    out = {}
    for k, g in groups.items():
        n_rep = sum(r["reproduced"] for r in g)
        out[k] = {"n": len(g), "reproduced": n_rep, "fraction": n_rep / len(g) if g else None}
    return out
