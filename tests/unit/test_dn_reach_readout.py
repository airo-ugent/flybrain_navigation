"""RO-lin on restricted DN columns (scripts/run_dn_reach_readout.py) on synthetic states."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from flybrain.readout.ridge import nested_cv

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "run_dn_reach_readout", ROOT / "scripts" / "run_dn_reach_readout.py"
)
rr = sys.modules.setdefault(_spec.name, importlib.util.module_from_spec(_spec))
_spec.loader.exec_module(rr)


def _data(n_rooms=12, t=60, n=30, seed=0):
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(n_rooms), t)
    x = rng.normal(0, 5, (len(blocks), n))  # SD above the 1 Hz floor
    return rng, x, blocks


def test_column_sets():
    s = np.array([0.9, 0.0, 0.6, 0.2, 0.51, 0.5, 0.0, 0.1, 0.3, 0.05])
    off = np.array([0.6, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sets = rr.column_sets(s, off)
    assert sets["all"].tolist() == list(range(10))
    assert sets["reached"].tolist() == [0, 2, 4]  # strictly above 0.5
    assert sets["fixed"].tolist() == [0, 3]
    draws = [sets[f"random-{k}"] for k in rr.SEEDS]
    for d in draws:
        assert len(d) == 3 and len(set(d)) == 3 and not set(d) & {0, 2, 4}
    assert len({tuple(d) for d in draws}) > 1  # the seeds differ
    again = rr.column_sets(s, None)
    assert "fixed" not in again
    assert all(np.array_equal(again[f"random-{k}"], sets[f"random-{k}"]) for k in rr.SEEDS)  # seeded


def test_plan_equals_nested_cv():
    rng, x, blocks = _data()
    y = np.column_stack([x[:, :3] @ [0.2, -0.1, 0.05], np.zeros(len(x))]) + rng.normal(0, 1, (len(x), 2))
    out = rr.ncv(x, y, blocks)
    ref = nested_cv(x, y, blocks)
    assert np.isclose(out["plan"]["I"], ref["I"], rtol=0, atol=1e-12)
    assert np.allclose(out["plan"]["r2"], ref["r2"], rtol=0, atol=1e-12)
    assert [lam[0] for lam in out["plan"]["lam"]] == ref["lam"]


def test_known_fit_and_per_output_lambda():
    rng, x, blocks = _data(seed=1)
    w = rng.normal(0, 1, x.shape[1])
    y = np.column_stack([x @ w + rng.normal(0, 0.01, len(x)), rng.normal(0, 1, len(x))])  # signal, pure noise
    out = rr.ncv(x, y, blocks)
    for m in ("plan", "per_output"):
        assert out[m]["r2"][0] > 0.999
        assert out[m]["r2"][1] < 0.01
    lam = np.array(out["per_output"]["lam"])
    assert (lam[:, 0] <= 1.0).all()  # the signal keeps a small lambda
    assert (lam[:, 1] >= 1e4).all()  # the noise output shrinks
    assert set(lam.ravel()) <= set(rr.WIDE.tolist())
