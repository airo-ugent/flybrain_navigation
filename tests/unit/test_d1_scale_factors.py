"""Scale factors on the D1 loom pathway (PI decision 27): scripts/fit_d1_scale_factors.py and their use in
scripts/run_d1_gates.py, on synthetic engines and gate scores."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
import yaml

from flybrain.core.operating_point import core_engine

REPO = Path(__file__).resolve().parents[2]
FIT_CFG = REPO / "experiments/D1_gates/scale_factors_fit.yaml"
GATES_CFG = REPO / "experiments/D1_gates/gates_abcd_30_scaled.yaml"


def _module(name: str, file: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def g():
    return _module("flybrain_scripts_run_d1_gates", "run_d1_gates.py")


@pytest.fixture(scope="module")
def fit():
    return _module("flybrain_scripts_fit_d1_scale_factors", "fit_d1_scale_factors.py")


TYPES = pd.Series(["LPLC2", "LC4", "DNp01", "MDN", "other"])


def test_factors_reach_their_types(g):
    w = sp.csr_matrix(np.ones((5, 5)) - np.eye(5))  # every neuron onto every other
    gain = g.type_gain(TYPES, {"LPLC2": 2.0, "DNp01": 0.5})
    assert gain.tolist() == [2.0, 1.0, 0.5, 1.0, 1.0]
    ws = g.scaled_weights(w, gain).toarray()
    np.testing.assert_array_equal(ws, w.toarray() * gain[None, :])  # every input onto a type, nothing else
    assert w.toarray()[0, 2] == 1.0  # the source is left as it was
    with pytest.raises(ValueError):
        g.type_gain(TYPES, {"LPLC4": 2.0})
    with pytest.raises(ValueError):
        g.type_gain(TYPES, {"MDN": 0.0})


def test_front_end_current_is_scaled_on_the_type_in_an_engine(g):
    """Two VPN-like neurons (LPLC2, other) under the same held current: the factor scales LPLC2's g."""
    eng = core_engine(sp.csr_matrix((2, 2)), 0.275, 0.0, dt_ms=1.0, batch=1, seed=0)
    eng.v[:] = -52.0
    gain = g.type_gain(pd.Series(["LPLC2", "other"]), {"LPLC2": 2.0})
    cur = np.full((10, 1, 2), 3.0, dtype=np.float32) * gain.astype(np.float32)
    g.run_core(eng, cur, slice(None), torch.ones(1, 1), warmup_steps=0)
    assert eng.v.numpy()[0] == pytest.approx([-46.0, -49.0], abs=0.05)


def _bc(lplc2: float, gf_loom: float, gf_ctrl: float) -> dict:
    """A gate_b_c-shaped score: LPLC2 above every control in ``lplc2`` of the trials; GF raised."""
    raised = {"bc_loom_x": gf_loom, "bc_recede_x": gf_ctrl, "bc_translate_x": 0.0, "bc_dim_x": 0.0}
    return {
        "LPLC2_R": {"all": lplc2, "each": {}},
        "DNp01_R": {"baseline": {"raised_fraction": raised, "margin_hz": 1.0}},
    }


def test_slack_is_the_gate_criterion(fit):
    assert fit.slack(_bc(0.8, 0, 0), "LPLC2_R") >= 0 > fit.slack(_bc(0.79, 0, 0), "LPLC2_R")
    assert fit.slack(_bc(0, 0.8, 0.1), "DNp01_R") == pytest.approx(0.0)
    assert fit.slack(_bc(0, 1.0, 0.2), "DNp01_R") == pytest.approx(-0.1)  # a control raised too often
    assert fit.slack(_bc(0, 0.5, 0.0), "DNp01_R") == pytest.approx(-0.3)


def test_one_point_grid_is_the_identity(g, fit):
    calls = []
    factors, rows = fit.fit(["LPLC2", "DNp01"], [1.0], lambda fs: calls.append(fs) or _bc(0.1, 0.0, 0.0))
    assert factors == {"LPLC2": 1.0, "DNp01": 1.0} and calls == [factors] and len(rows) == 1
    w = sp.random(5, 5, density=0.6, random_state=0, format="csr")
    ws = g.scaled_weights(w, g.type_gain(TYPES, factors))
    np.testing.assert_array_equal(ws.data, w.data)
    np.testing.assert_array_equal(ws.indices, w.indices)


def test_coordinate_pass_in_order_with_ties_to_one(fit):
    """LPLC2 is best at 2 (GF does not care); GF ties at 0.25 and 0.5 (its best), so 0.5 wins."""
    grid = [0.25, 0.5, 1.0, 2.0, 4.0]
    calls = []

    def evaluate(fs):
        calls.append(dict(fs))
        gf = 0.9 if fs["DNp01"] < 1 and fs["LPLC2"] == 2.0 else 0.0
        return _bc({2.0: 0.9, 4.0: 0.5}.get(fs["LPLC2"], 0.0), gf, 0.0)

    factors, rows = fit.fit(["LPLC2", "DNp01"], grid, evaluate)
    assert factors == {"LPLC2": 2.0, "DNp01": 0.5}
    assert len(calls) == len(rows) == 1 + 2 * (len(grid) - 1)  # the held point is evaluated once
    assert all(c["DNp01"] == 1.0 for c in calls[:5]) and all(c["LPLC2"] == 2.0 for c in calls[5:])
    assert (
        rows[0]["slack"]["LPLC2"] == pytest.approx(-0.8)
        and rows[0]["gate"]["LPLC2_R"]["above_every_control"] == 0
    )


def test_fitting_and_verdict_halves_are_disjoint(g):
    """The fit's trial i starts from the gate run's trial i state; the verdict half is the rest."""
    cfg = SimpleNamespace(device="cpu", dt=1.0, warmup_ms=0.0, drive="poisson", drive_mv=0.0, drive_hz=1.0,
                          kick_frac=None, gain_mv=0.06875, seed=0, step="deterministic")  # fmt: skip
    w = sp.csr_matrix(np.ones((4, 4)) - np.eye(4))
    fit_eng = g.engine(w, cfg, batch=2 * 3, n_frames=2, states=3, cap=1)  # 2 stimuli x 3 fitting trials
    gate_eng = g.engine(w, cfg, batch=2 * 6, n_frames=2, states=6, cap=1)  # 2 stimuli x 6 trials
    fv, gv = fit_eng.v.numpy(), gate_eng.v.numpy()
    np.testing.assert_array_equal(fv[:3], gv[:3])
    np.testing.assert_array_equal(fv[3:], fv[:3])  # every stimulus starts trial i from the same state
    assert not any(np.array_equal(a, b) for a in gv[3:6] for b in fv)
    r = {"bc_loom": {"LPLC2_R": np.arange(6.0)[:, None] * np.ones((6, 4))}}
    assert g.trials_from(r, 3)["bc_loom"]["LPLC2_R"][:, 0].tolist() == [3.0, 4.0, 5.0]


def test_shipped_configs_agree(g, fit):
    """The fit config's point equals the scaled gates config's, and its fitting half leaves a verdict half."""
    f = fit.FitConfig.from_yaml(FIT_CFG)
    c = g.GatesConfig.from_yaml(GATES_CFG)
    assert all(getattr(f, k) == getattr(c, k) for k in g.POINT_FIELDS) and c.g_fe_grid == [f.g_fe]
    assert f.instances == c.instances and 0 < f.trials < c.trials
    assert f.types == list(fit.READOUT) and 1.0 in f.grid
    reg = g.GatesConfig.from_yaml(REPO / "experiments/D1_gates/gates_abcd_30_registered.yaml")
    assert "scale_factors" not in reg.model_dump(mode="json")  # the registered config keeps its hash


def test_load_factors_refuses_pending_and_another_point(g, fit, tmp_path):
    f = fit.FitConfig.from_yaml(FIT_CFG)
    base = g.GatesConfig.from_yaml(GATES_CFG)
    with pytest.raises(SystemExit, match="PENDING"):
        g.load_factors(base.model_copy(update={"scale_factors": g.PENDING}))
    doc = {
        "point": {k: getattr(f, k) for k in g.POINT_FIELDS} | {"g_fe_grid": [f.g_fe]},
        "fit_trials": f.trials,
        "factors": {p: {"LPLC2": 1.0} for p in f.instances},
    }
    (tmp_path / "factors.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    cfg = base.model_copy(update={"scale_factors": str(tmp_path)})
    got, sha = g.load_factors(cfg)
    assert got["fit_trials"] == 15 and len(sha) == 64
    for update in (
        {"gain_mv": 0.1},
        {"g_fe_grid": [0.035]},
        {"trials": 15},
        {"instances": [*f.instances[:1], "x"]},
    ):
        with pytest.raises(SystemExit):
            g.load_factors(cfg.model_copy(update=update))
