"""A sub-threshold Poisson background (PI decision 58; docs/decisions/wp1-subthreshold-drive.md): kicks of
``kick_frac`` of the 7 mV from rest to threshold instead of Shiu's ``w_syn x f_poi``, on every path that
drives the engine, with Shiu's kick and the stored configs unchanged when the field is absent."""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from flybrain.core.engine import SpikeEvents, as_signed_csr
from flybrain.core.operating_point import core_engine, driven_engine, kick_params, poisson_events, run_point
from flybrain.core.params import LIFParams
from flybrain.core.torch_csr import SyncFreeCSREngine, TorchCSREngine

ROOT = Path(__file__).resolve().parents[2]
GAIN = 0.06875  # the decided gain (PI decision 20); Shiu's kick is 250 x 0.06875 = 17.1875 mV


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = sys.modules.setdefault(name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(mod)
    return mod


def test_kick_params():
    assert kick_params(GAIN) == replace(LIFParams(), w_syn_mv=GAIN)  # absent: Shiu's f_poi, unchanged
    assert kick_params(GAIN).w_poisson_mv == 17.1875
    for frac in (0.25, 0.5, 1.0):
        assert kick_params(GAIN, frac).w_poisson_mv == pytest.approx(7.0 * frac, rel=1e-12)
        assert kick_params(0.55, frac).w_poisson_mv == pytest.approx(7.0 * frac, rel=1e-12)  # any gain
    for bad in (0.0, -0.5):
        with pytest.raises(ValueError, match="positive"):
            kick_params(GAIN, bad)


def _one_kick(kick_frac, dt_ms: float, cls=None, **kw) -> int:
    """Spikes of a resting neuron without input synapses after one scheduled kick (the sync-free step needs
    an edge: one of 1e-30 synapses from the other, silent neuron)."""
    w = as_signed_csr(sp.csr_matrix(([1e-30], ([1], [0])), shape=(2, 2)))
    eng = core_engine(w, GAIN, 0.0, dt_ms=dt_ms, batch=1, seed=0, kick_frac=kick_frac,
                      **({"cls": cls, **kw} if cls else {}))  # fmt: skip
    eng.v.fill_(-52.0)
    eng.set_input(input_spikes=SpikeEvents(np.array([0]), np.array([0]), np.array([3])))
    eng.step(round(50 / dt_ms))
    return int(eng.spike_counts().sum())


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_a_sub_threshold_kick_never_fires_a_resting_neuron(dt):
    """0.5 of the distance never fires; Shiu's kick (2.46 of it at this gain) always does. 1.0 lands exactly
    on the threshold, which is strict (v > v_th), and the leak of the next step pulls it back, so it does
    not fire either; 1.1 does (the leak of one step is 0.5% at 0.1 ms, 4.9% at 1 ms)."""
    sync = {"cls": SyncFreeCSREngine, "chunk_steps": 10, "max_spikes": 8, "max_edges": 64}
    for kw in ({}, sync):
        assert _one_kick(0.5, dt, **kw) == 0
        assert _one_kick(1.0, dt, **kw) == 0
        assert _one_kick(1.1, dt, **kw) == 1
        assert _one_kick(None, dt, **kw) == 1


def _mean_depolarisation(rate_hz: float, kick_frac: float, n: int = 2000) -> float:
    eng = driven_engine(sp.csr_matrix((n, n)), GAIN, "poisson", rate_hz, np.ones(n, bool), dt_ms=1.0,
                        n_steps=2500, seed=0, kick_frac=kick_frac)  # fmt: skip
    eng.v.fill_(-52.0)
    eng.step(500)
    vs = []
    for _ in range(2000):
        eng.step(1)
        vs.append(float(eng.v.mean()) + 52.0)
    return float(np.mean(vs))


def test_background_depolarises_as_shot_noise():
    """Mean depolarisation of an unconnected neuron is r dt x A / (1 - exp(-dt / 20 ms)) (Campbell, r A tau
    in continuous time). 20 Hz at 0.25 (A = 1.75 mV): 0.718 mV (0.700 continuous); 10 Hz: 0.359 mV, the
    level a 1 Hz Shiu kick (17.19 mV) would give if it did not fire (0.344 mV): equal r x A at 9.82 Hz."""
    em = math.exp(-1.0 / 20.0)
    for rate in (10.0, 20.0):
        want = rate / 1000 * 0.25 * 7.0 / (1 - em)
        assert _mean_depolarisation(rate, 0.25) == pytest.approx(want, rel=0.03)
    assert pytest.approx(1.0 * 17.1875 * 0.020, rel=1e-3) == 9.82 * 1.75 * 0.020


def test_drive_alone_rates_at_fraction_and_rate():
    """Rates of unconnected neurons under the background alone (dt 1 ms, the decided gain): 0.25 stays
    silent to 10 Hz and nearly so at 20 Hz; 0.5 fires through summation from about 10 Hz (two kicks within
    a few ms cross); Shiu's kick fires at the rate, minus kicks in the refractory steps."""
    w = sp.csr_matrix((400, 400))

    def rate(hz, frac):
        r, _ = run_point(w, GAIN, hz, dt_ms=1.0, warmup_ms=200.0, record_ms=5000.0, drive="poisson",
                         kick_frac=frac)  # fmt: skip
        return float(r.mean())

    assert rate(10.0, 0.25) == 0.0
    assert rate(20.0, 0.25) < 0.01
    assert rate(5.0, 0.5) < 0.05
    assert 0.5 < rate(20.0, 0.5) < 1.5
    assert 6.0 < rate(50.0, 0.5) < 10.0
    assert rate(20.0, None) == pytest.approx(20.0 * (1 - 0.04), rel=0.05)


def test_kicks_shared_and_deterministic():
    """The kicks are drawn from (seed, step) as before, whatever their size: the same events at every
    fraction, the same rates on a repeat."""
    w = sp.random(80, 80, density=0.1, random_state=0, format="csr")
    w.data = np.round(np.random.default_rng(0).normal(0, 20, w.nnz))
    kw = {"dt_ms": 1.0, "n_steps": 400, "seed": 3, "batch": 2}
    full = driven_engine(w, GAIN, "poisson", 20.0, np.ones(80, bool), **kw)
    sub = driven_engine(w, GAIN, "poisson", 20.0, np.ones(80, bool), kick_frac=0.5, **kw)
    assert full._kicks.keys() == sub._kicks.keys()
    assert all(torch.equal(full._kicks[k], sub._kicks[k]) for k in full._kicks)
    runs = [run_point(w, GAIN, 50.0, dt_ms=1.0, warmup_ms=50.0, record_ms=500.0, drive="poisson",
                      kick_frac=0.5, seed=1)[0] for _ in range(2)]  # fmt: skip
    assert np.array_equal(*runs) and runs[0].sum() > 0


def test_absent_field_is_todays_engine_bit_for_bit():
    """Without kick_frac the engine is built from the same params as before the field, so its spikes are
    those of an engine built directly from Shiu's parameters at the gain."""
    w = sp.random(80, 80, density=0.1, random_state=0, format="csr")
    w.data = np.round(np.random.default_rng(0).normal(0, 20, w.nnz))
    eng = driven_engine(w, GAIN, "poisson", 20.0, np.ones(80, bool), dt_ms=1.0, n_steps=300, seed=2, batch=2)
    assert eng.params == replace(LIFParams(), w_syn_mv=GAIN)
    ref = TorchCSREngine(w, replace(LIFParams(), w_syn_mv=GAIN), dt_ms=1.0, batch=2, seed=2)
    ref.v.copy_(eng.v)
    ref.set_input(input_spikes=poisson_events(np.ones(80, bool), 20.0, 300, dt_ms=1.0, batch=2, seed=2))
    eng.step(300)
    ref.step(300)
    assert np.array_equal(eng.spike_counts(), ref.spike_counts())


# -- the paths that drive the engine ------------------------------------------------------------------------

STORED = {  # config hashes before the field (HEAD 9437897); they must not move
    ("run_openloop_pilot", "PilotConfig", "experiments/E3_openloop/pilot_t1_k5_ego.yaml"):
        "e19bd72e7c58d990187654d03fe496edbbf8731111d8be1b2b0972bc89da9028",
    ("run_openloop_pilot", "PilotConfig", "experiments/E3_openloop/oppoint/oppoint_g005_d1.yaml"):
        "12594988cc056170b1e167f8506b5c7ad5e7a167491b0b1a0dc49cd40409b45f",
    ("run_d1_gates", "GatesConfig", "experiments/D1_gates/gates_abcd_30_registered.yaml"):
        "f14cdee22051444b095daa0eb38e05609d3c381d8bebfa9f83e27a05eed4def8",
    ("fit_d1_scale_factors", "FitConfig", "experiments/D1_gates/scale_factors_fit.yaml"):
        "396bacb9b7b24f20c27b3739450c0b0db3e770a6e5be717d6cbd186c4689f98e",
    ("run_regime_check", "FrontendGridConfig", "experiments/E3_openloop/oppoint/regime_oppoint_g005.yaml"):
        "823cd723dcdc2504bfd6e1e0505d52516c593cd5d028ab7a5f4b581b20859f9a",
    ("run_regime_check", "FrontendGridConfig", "experiments/E1_engine_gate/regime_registered_19.yaml"):
        "0fe96c341638a3cfce1e0bfa0ea3e8f8646e9b86b847a72c0d832b5e526c5f29",
}  # fmt: skip


@pytest.mark.parametrize("key", list(STORED))
def test_stored_configs_keep_their_hash_and_a_set_kick_enters_it(key):
    script, cls_name, path = key
    cls = getattr(_load(script), cls_name)
    cfg = cls.from_yaml(ROOT / path)
    field = "kick_fracs" if cls_name == "FrontendGridConfig" else "kick_frac"
    assert getattr(cfg, field) is None and field not in cfg.model_dump(mode="json")
    assert cfg.config_hash() == STORED[key]
    value = [0.25, 0.5] if field == "kick_fracs" else 0.5
    sub = cls.model_validate(cfg.model_dump(mode="json") | {field: value})
    assert sub.model_dump(mode="json")[field] == value and sub.config_hash() != cfg.config_hash()
    bad = [0.0] if field == "kick_fracs" else -1.0
    with pytest.raises(ValueError):
        cls.model_validate(cfg.model_dump(mode="json") | {field: bad})


def test_subthreshold_regime_config():
    rc = _load("run_regime_check")
    cfg = rc.load_config(
        "frontend", ROOT / "experiments/E1_engine_gate/subthreshold/regime_subthreshold_g005.yaml"
    )
    assert cfg.kick_fracs == [0.25, 0.5] and cfg.gains_mv == [0.06875] and cfg.g_fe == 0.05
    assert cfg.band_hz == (0.5, 10.0) and cfg.step == "deterministic"
    cols = rc.fe_columns(cfg)
    assert cols[0] == (None, 0.0) and len(cols) == 9  # rate 0 has no kicks: once
    assert cols[1:] == [(k, r) for k in (0.25, 0.5) for r in (5.0, 10.0, 20.0, 50.0)]
    assert "Poisson kicks of 0.25, 0.5 of rest to threshold" in " / ".join(rc.fe_stand_ins(cfg))
    old = rc.load_config("frontend", ROOT / "experiments/E3_openloop/oppoint/regime_oppoint_g005.yaml")
    assert rc.fe_columns(old) == [(None, r) for r in old.rates_hz]


def test_frontend_point_scales_the_kick():
    """The regime grid's point with the front end on hands the column's fraction to the engine: at 0.5 and
    no currents an unconnected core fires far below Shiu's kick at the same rate."""
    rc = _load("run_regime_check")
    n, vpn, dn = 60, np.arange(10), np.arange(20, 60)
    cfg = SimpleNamespace(dt=1.0, warmup_ms=20.0, seed=0, g_fe=1.0)
    cur = np.zeros((1, 25, 10), np.float32)
    full = rc.fe_point(sp.csr_matrix((n, n)), GAIN, None, 20.0, cur, vpn, dn, cfg)["counts"].sum()
    half = rc.fe_point(sp.csr_matrix((n, n)), GAIN, 0.5, 20.0, cur, vpn, dn, cfg)["counts"].sum()
    assert full > 100 and half < full / 10


def test_alone_at_best_and_labels_with_kicks():
    rc = _load("run_regime_check")
    rows = [{"gain_mv": 0.1, "drive": 5.0, "kick_frac": k, "frac_in_band": k} for k in (0.25, 0.5)]
    rows.append({"gain_mv": 0.1, "drive": 0.0, "frac_in_band": 0.1})
    nets = {"a": {"best": rows[1]}, "b": {"best": rows[2]}}
    assert rc.alone_at_best(nets, rows) == {"a": 0.5, "b": 0.1}
    assert [rc.point_label(r) for r in rows] == ["5 kick 0.25", "5 kick 0.5", "0"]
    for n in nets:
        nets[n].update(passes=True, echo_state={"passes": True})
    best = rc.verdict(nets, {"identity/x": ["a", "b"]}, [])["connectome_best_drive"]
    assert best == {"a": "5 kick 0.5", "b": "0"}


def test_pilot_and_gates_engines_pass_the_kick(monkeypatch):
    """run_openloop_pilot.engine and run_d1_gates.engine build their engine with the config's kick_frac;
    the pilot's stand-ins name it."""
    pilot, gates = _load("run_openloop_pilot"), _load("run_d1_gates")
    w = sp.csr_matrix((30, 30))
    for kick in (None, 0.25):
        pc = pilot.PilotConfig.model_construct(dt=1.0, warmup_ms=20.0, gain_mv=GAIN, drive_hz=20.0,
                                               kick_frac=kick, step="compiled")  # fmt: skip
        eng, _ = pilot.engine(w, 2, 3, pc, 0, "cpu")
        gc = gates.GatesConfig.model_construct(dt=1.0, warmup_ms=20.0, gain_mv=GAIN, drive="poisson",
                                               drive_hz=20.0, drive_mv=0.0, kick_frac=kick, seed=0,
                                               device="cpu", step="compiled")  # fmt: skip
        eng2 = gates.engine(w, gc, 2, 3, None, 1)
        assert eng.params == eng2.params == kick_params(GAIN, kick)
    pc = pilot.PilotConfig.from_yaml(ROOT / "experiments/E3_openloop/pilot_t1_k5_ego.yaml")
    assert "of rest to threshold" not in pilot.stand_ins(pc)[0]
    sub = pc.model_copy(update={"kick_frac": 0.25})
    assert "kicks of 0.25 of rest to threshold" in pilot.stand_ins(sub)[0]
    assert "kick_frac" in gates.POINT_FIELDS
