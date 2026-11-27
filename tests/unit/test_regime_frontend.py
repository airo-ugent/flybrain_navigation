"""The regime grid with the front end on (scripts/run_regime_check.py ``frontend``)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _rc():
    spec = importlib.util.spec_from_file_location(
        "run_regime_check", ROOT / "scripts" / "run_regime_check.py"
    )
    rc = sys.modules.setdefault(spec.name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(rc)
    return rc


def test_config_loads():
    cfg = _rc().load_config("frontend", ROOT / "experiments" / "E1_engine_gate" / "regime_frontend.yaml")
    assert cfg.g_fe > 0 and len(cfg.caches) == 2 and cfg.record_ms % 20 == 0


def test_echo_passes_on_equal_rows_and_fails_on_lasting_difference():
    rc = _rc()
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 10, (50, 8))
    same = np.stack([a, a, a, a])
    e = rc.fe_echo(same, 200.0, 1000.0)
    assert e["passes"] and e["episodes"][0]["settle_ms"] == 200.0
    late = same.copy()
    late[3, 40:] += 5.0  # episode 2, state b drifts at the end
    e = rc.fe_echo(late, 200.0, 1000.0)
    assert not e["passes"] and e["episodes"][0]["passes"] and not e["episodes"][1]["passes"]
    early = same.copy()
    early[1, :10] += 5.0  # converges after 10 frames: settles at 200 + 200 ms
    assert rc.fe_echo(early, 200.0, 1000.0)["episodes"][0]["settle_ms"] == 400.0


def test_point_rows_share_initial_states_and_currents_reach_the_vpns():
    """CPU per-step engine: a network without recurrence, currents only into the VPNs; rows of the same
    initial state but different episodes differ only through their currents."""
    rc = _rc()
    n, vpn, dn = 40, np.arange(10), np.arange(20, 40)
    w = sp.csr_matrix((n, n))
    cfg = SimpleNamespace(
        dt=1.0, warmup_ms=20.0, record_ms=200.0, seed=0, g_fe=1.0, band_hz=(0.5, 5.0), echo_window_ms=100.0
    )
    cur = np.zeros((2, 10, 10), np.float32)
    cur[1] = 50.0  # episode 2 drives its VPNs hard
    rec = rc.fe_point(w, 0.275, None, 5.0, cur, vpn, dn, cfg)
    c = rec["counts"]
    assert c.shape == (4, n)
    assert (c[0] == c[1]).all() and (c[0] == c[2])[10:].all()  # no recurrence: states converge, no spread
    assert c[2, vpn].sum() > c[0, vpn].sum()
    rates, pt = rc.fe_summary(rec, cfg, pd.Series(["a"] * 20 + ["b"] * 20), vpn, dn)
    assert rates.shape == (n,) and pt["vpn_rate_hz"] > 0 and pt["echo_state"]["passes"]


def test_drive_alone_is_read_at_each_networks_best_gain_and_rate():
    rows = [{"gain_mv": g, "drive": d, "frac_in_band": g + d} for g in (0.1, 0.2) for d in (1.0, 2.0)]
    nets = {"a": {"best": {"gain_mv": 0.1, "drive": 2.0}}, "b": {"best": {"gain_mv": 0.2, "drive": 1.0}}}
    assert _rc().alone_at_best(nets, rows) == {"a": 2.1, "b": 1.2}


def test_frontend_grid_runs_the_configured_gpu_step(monkeypatch, tmp_path):
    """PI decision 3 on the regime check's front-end grid: ``step: deterministic`` validates, enters the
    dump (so it keys new outputs) while the existing configs keep theirs, and ``gpu_point`` hands it to
    ``states.gpu_step`` (here a CPU stand-in)."""
    rc = _rc()
    path = ROOT / "experiments" / "E1_engine_gate" / "regime_frontend.yaml"
    old = rc.load_config("frontend", path)
    assert old.step == "compiled" and "step" not in old.model_dump(mode="json")
    det = old.model_copy(update={"step": "deterministic"})
    assert rc.FrontendGridConfig.model_validate(det.model_dump(mode="json")).step == "deterministic"
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) | {"step": "deterministic", "g_fe": 0.025}
    (tmp_path / "sweep.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    sweep = rc.load_config("frontend", tmp_path / "sweep.yaml")  # as the g_fe sweep configs
    assert sweep.step == "deterministic" and sweep.model_dump(mode="json")["step"] == "deterministic"
    stand_ins = " / ".join(rc.fe_stand_ins(sweep))
    assert "g_fe 0.025 from the config" in stand_ins and "the deterministic GPU engine step" in stand_ins
    asked = []
    monkeypatch.setattr(rc.states, "gpu_step", lambda batch, dt, cap, step: asked.append(step) or {})
    n, vpn, dn = 30, np.arange(10), np.arange(20, 30)
    cfg = SimpleNamespace(dt=1.0, warmup_ms=20.0, seed=0, g_fe=1.0, step="deterministic")
    rec = rc.gpu_point(
        sp.csr_matrix((n, n)), 0.275, None, 5.0, np.zeros((1, 5, 10), np.float32), vpn, dn, cfg, [1]
    )
    assert asked == ["deterministic"] and rec["counts"].shape == (2, n)
