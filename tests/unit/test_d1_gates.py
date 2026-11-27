"""D1 gates (b) to (d) through the chain (scripts/run_d1_gates.py): stimuli, injection, gate arithmetic."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from flybrain.core.operating_point import core_engine
from flybrain.frontend.eye_sampler import eye_tangent_frame, tangent_deg
from flybrain.frontend.flyvis_wrapper.stimuli import GREY, LatticeStimulus
from flybrain.frontend.stimuli import motion_energy

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def g():
    name = "flybrain_scripts_run_d1_gates"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "run_d1_gates.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _dir(az_deg: float, el_deg: float = 0.0) -> np.ndarray:
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([[np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]])


def test_tangent_frame_of_right_eye(g):
    frame = eye_tangent_frame(_dir(-60.0)[0], "R")
    assert np.allclose(tangent_deg(_dir(-60.0), frame), 0.0, atol=1e-9)
    assert np.allclose(tangent_deg(_dir(-50.0), frame), [[10.0, 0.0]], atol=1e-6)  # anterior is +x
    assert np.allclose(tangent_deg(_dir(-60.0, 10.0), frame), [[0.0, 10.0]], atol=1e-6)  # dorsal is +y


def test_panorama_direction_0_turns_counter_clockwise(g):
    p = {"kind": "panorama", "direction_deg": 0.0, "speed_deg_s": 30.0, "period_deg": 30.0,
         "contrast": 1.0, "n_stim_frames": 100}  # fmt: skip
    frame = eye_tangent_frame(_dir(-60.0)[0], "R")
    assert g.world_scene(p, frame, 0, -0.02, 0.02) is None  # grey lead-in
    s0, s1 = g.world_scene(p, frame, 0, 0.0, 0.02), g.world_scene(p, frame, 10, 0.2, 0.02)
    # the pattern seen at azimuth a at t = 0 is at a + 6 deg (to the left) 0.2 s later
    for a in (-70.0, -10.0, 40.0):
        assert s1(_dir(a + 6.0))[0] == pytest.approx(s0(_dir(a))[0])
    q = {**p, "direction_deg": 180.0}
    s1 = g.world_scene(q, frame, 10, 0.2, 0.02)
    assert s1(_dir(-16.0))[0] == pytest.approx(g.world_scene(q, frame, 0, 0.0, 0.02)(_dir(-10.0))[0])


def test_loom_in_eye_frame(g):
    frame = eye_tangent_frame(_dir(-60.0)[0], "R")
    p = {"kind": "looming_disc_loom", "size_deg": [None, 10.0], "centre_deg": [0.0, 0.0], "disc_level": 0.0,
         "aperture_deg": 69.6}  # fmt: skip
    assert g.world_scene(p, frame, 0, -0.02, 0.02) is None
    sc = g.world_scene(p, frame, 1, 0.0, 0.02)
    assert sc(_dir(-60.0))[0] == 0.0 and sc(_dir(-56.0))[0] == 0.0 and sc(_dir(-54.0))[0] == GREY


def test_translating_disc_is_rematched_on_the_sampled_columns(g):
    frame = eye_tangent_frame(_dir(-60.0)[0], "R")
    az, el = np.meshgrid(np.linspace(-140.0, 20.0, 80), np.radians(np.linspace(-70.0, 70.0, 70)))
    a = np.radians(az)
    dirs = np.stack([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)], axis=-1).reshape(-1, 3)

    def columns(sc):  # a stand-in sampler: the scene at a grid of directions, split into two "eyes"
        return sc(dirs).reshape(2, -1)

    sizes = [None] * 4 + [6.0, 9.0, 13.0, 18.0, 25.0, 34.0]
    loom_p = {"kind": "looming_disc_loom", "size_deg": sizes, "centre_deg": [0.0, 0.0], "disc_level": 0.0,
              "aperture_deg": 69.6}  # fmt: skip
    grey = columns(lambda d: np.full(len(d), GREY))
    loom = np.stack(
        [
            grey if (sc := g.world_scene(loom_p, frame, k, 0.0, 0.02)) is None else columns(sc)
            for k in range(10)
        ]
    )
    p = {"kind": "translating_disc", "direction_deg": 0.0, "diameter_deg": 25.0, "disc_level": 0.0,
         "aperture_deg": 69.6}  # fmt: skip
    st = LatticeStimulus(np.full((10, 721), GREY, dtype=np.float32), 0.02, 4, p)
    out, info = g.translate_columns(st, loom, frame, columns)
    assert info["n_energy_capped"] == 0 and info["path_deg"][:4] == [None] * 4
    assert np.array_equal(out[:4], np.repeat(grey[None], 4, axis=0))
    e_loom, e_tr = (motion_energy(x.reshape(10, -1)) for x in (loom, out))
    np.testing.assert_allclose(e_tr[4:], e_loom[4:], rtol=0.02)  # frame by frame, to the bisection step


def test_receding_disc_is_rematched_on_the_sampled_columns(g):
    frame = eye_tangent_frame(_dir(-60.0)[0], "R")
    az, el = np.meshgrid(np.linspace(-140.0, 20.0, 80), np.radians(np.linspace(-70.0, 70.0, 70)))
    a = np.radians(az)
    dirs = np.stack([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)], axis=-1).reshape(-1, 3)

    def columns(sc):
        return sc(dirs).reshape(2, -1)

    sizes = [None] * 4 + [6.0, 9.0, 13.0, 18.0, 25.0, 34.0, 34.0]
    loom_p = {"kind": "looming_disc_loom", "size_deg": sizes, "centre_deg": [0.0, 0.0], "disc_level": 0.0,
              "aperture_deg": 69.6}  # fmt: skip
    grey = columns(lambda d: np.full(len(d), GREY))
    scenes = [g.world_scene(loom_p, frame, k, 0.0, 0.02) for k in range(11)]
    loom = np.stack([grey if sc is None else columns(sc) for sc in scenes])
    loom_st = LatticeStimulus(np.full((11, 721), GREY, dtype=np.float32), 0.02, 4, loom_p)
    st = LatticeStimulus(np.full((11, 721), GREY, dtype=np.float32), 0.02, 4,
                         {**loom_p, "kind": "looming_disc_recede"})  # fmt: skip
    out, info = g.recede_columns(st, loom, loom_st, frame, columns)
    e_loom, e_rec = (motion_energy(x.reshape(11, -1)) for x in (loom, out))
    assert e_rec.sum() == pytest.approx(e_loom.sum(), rel=0.02) and not info["energy_capped"]
    assert 6.0 < info["start_deg"] < 34.0
    np.testing.assert_array_equal(out[:4], loom[:4])  # the grey lead-in is untouched
    np.testing.assert_array_equal(out[-1], loom[4])  # it ends at the loom's first frame
    dark = (out[4:] < 0.25).sum(axis=(1, 2))
    assert np.all(np.diff(dark) <= 0) and dark[0] > dark[-1]  # it only recedes


def test_injection_relaxes_g_to_the_current(g):
    eng = core_engine(sp.csr_matrix((2, 2)), 0.275, 0.0, dt_ms=1.0, batch=1, seed=0)
    eng.v[:] = -52.0
    cur = np.array([[[3.0, -2.0]]] * 10, dtype=np.float32)  # 10 frames of 20 ms, one row
    g.run_core(eng, cur, slice(None), torch.ones(1, 1), warmup_steps=0)
    # g is a sawtooth whose time average is I, so v settles at rest + I (tau_m 20 ms, 200 ms run)
    assert eng.v.numpy()[0] == pytest.approx([-49.0, -54.0], abs=0.05)
    assert eng.recorded_ms == 200.0


def test_response_spiked_beats(g):
    r = np.array([[1.0, 1.0, 5.0, 3.0], [0.0, 2.0, 2.0, 0.0]])
    assert g.response(r, 2, 1).tolist() == [3.0, -1.0]
    assert g.spiked(r, 3).tolist() == [True, False]
    b = g.beats(np.array([2.0, 1.0, 0.0]), {"x": np.array([1.0, 1.0, 1.0]), "y": np.array([0.0, 0.0, 0.0])})
    assert b == {"each": {"x": 1 / 3, "y": 2 / 3}, "all": 1 / 3}


READOUTS = ("LPLC2_R", "LC4_R", "MDN", "DNp01_R", "DNa01_L", "DNa01_R", "DNa02_L", "DNa02_R")


def _rates(n_trials: int, onset: int, n_frames: int, gain: dict[str, float]) -> dict[str, np.ndarray]:
    out = {k: np.zeros((n_trials, n_frames)) for k in READOUTS}
    for k, v in gain.items():
        out[k][:, onset:] = v
    return out


def test_gate_b_c_on_synthetic_rates(g):
    names = {k: f"bc_{k}_lv40ms" for k in g.LOOM_SET}
    up = {"LPLC2_R": 10.0, "LC4_R": 10.0, "MDN": 5.0, "DNp01_R": 50.0}
    r = {n: _rates(3, 4, 8, up if k == "loom" else {"LPLC2_R": 2.0}) for k, n in names.items()}
    out = g.gate_b_c(r, names, onset=4, base=2)
    assert out["LPLC2_R"]["all"] == 1.0 and out["LPLC2_R"]["meets"]
    assert out["DNp01_R"]["spikes"]["spike_fraction"] == {n: float(k == "loom") for k, n in names.items()}
    assert out["DNp01_R"]["spikes"]["meets"] and out["DNp01_R"]["meets"] and out["MDN"]["meets"]
    assert out["MDN"]["paired"]["all"] == 1.0
    r[names["dim"]]["LC4_R"][:, 4:] = 20.0  # the dimming control wins: LC4 fails
    assert not g.gate_b_c(r, names, onset=4, base=2)["LC4_R"]["meets"]


def test_baseline_scorer_margin_from_the_lead_in_spread(g):
    rng = np.random.default_rng(0)
    names = {k: f"bc_{k}_lv40ms" for k in g.LOOM_SET}
    lead = 195.0 + rng.normal(0.0, 8.0, size=(30, 1))  # tonic, trial-to-trial SD about 8 Hz
    r = {}
    for k, n in names.items():
        x = np.repeat(lead, 10, axis=1)  # every stimulus shares trial t's lead-in, as in the run
        x[:, 4:] += 50.0 if k == "loom" else 2.0  # loom +50 Hz over the trial's own lead-in, controls +2
        r[n] = {"LPLC2_R": x, "LC4_R": x, "DNp01_R": x, "MDN": np.zeros((30, 10))}
    out = g.gate_b_c(r, names, onset=4, base=2)
    gf = out["DNp01_R"]
    sd = float(lead.std(ddof=1))
    assert gf["baseline"]["lead_in_sd_hz"] == pytest.approx(sd)
    assert gf["baseline"]["margin_hz"] == pytest.approx(g.BASELINE_MARGIN_SD * sd)
    assert gf["baseline"]["raised_fraction"][names["loom"]] == 1.0
    assert all(gf["baseline"]["raised_fraction"][names[k]] == 0.0 for k in g.LOOM_SET[1:])
    assert gf["meets"]
    # tonic firing spikes in every trial: the raw spike-count criterion cannot be met
    assert set(gf["spikes"]["spike_fraction"].values()) == {1.0} and not gf["spikes"]["meets"]
    # a silent group that stays silent: margin 0 (no floor), nothing is raised
    mdn = out["MDN"]["baseline"]
    assert mdn["margin_hz"] == 0.0 and "margin_floor_hz" not in mdn and not out["MDN"]["meets"]
    # controls raised as much as the loom: the control half fails
    for k in g.LOOM_SET[1:]:
        r[names[k]]["DNp01_R"][:, 4:] += 48.0
    assert not g.gate_b_c(r, names, onset=4, base=2)["DNp01_R"]["meets"]


def test_silent_lead_in_with_fixed_late_spikes_is_judged_by_the_margin_not_a_floor(g):
    """PI decision 22: no one-spike floor. MDN (4 neurons, population mean) silent through the lead-in,
    then the same 3 spikes after onset in every trial of every stimulus (wp1-gates-at-point.md)."""
    names = {k: f"bc_{k}_lv40ms" for k in g.LOOM_SET}
    x = np.zeros((30, 10))
    x[:, [5, 7, 9]] = 1.0 / 4 / 0.02  # one spike of the 4-neuron group in a 20 ms frame, fixed frames
    r = {n: {k: x.copy() for k in READOUTS} for n in names.values()}
    mdn = g.gate_b_c(r, names, onset=4, base=2)["MDN"]
    bl = mdn["baseline"]
    # the margin is 2 SD of a silent lead-in, 0 Hz; the old one-spike floor was 2.08 Hz here
    assert bl["margin_hz"] == 0.0 and "margin_floor_hz" not in bl
    assert bl["response_hz"][names["loom"]] == pytest.approx([3 * 12.5 / 6] * 30)
    # the rise is the same for every stimulus, so the control half fails: the gate, not a floor, decides
    assert set(bl["raised_fraction"].values()) == {1.0} and not mdn["meets"]
    # the same late spikes after the loom only: met on the population mean, as for the giant fibre
    for k in g.LOOM_SET[1:]:
        r[names[k]]["MDN"][:, 4:] = 0.0
    assert g.gate_b_c(r, names, onset=4, base=2)["MDN"]["meets"]


def _stim(params: dict) -> LatticeStimulus:
    return LatticeStimulus(np.full((8, 721), GREY, dtype=np.float32), 0.02, 4, params)


def test_gate_d_sign_and_controls(g):
    stims = {
        "d_panorama_d0_v15": _stim({"kind": "panorama", "direction_deg": 0.0}),
        "d_panorama_d180_v15": _stim({"kind": "panorama", "direction_deg": 180.0}),
        "d_static_o0": _stim({"kind": "static_grating"}),
        "d_counterphase_o0_v15": _stim({"kind": "counterphase_grating"}),
    }
    r = {
        "d_panorama_d0_v15": _rates(3, 4, 8, {"DNa01_L": 4.0}),  # left > right: correct for d0
        "d_panorama_d180_v15": _rates(3, 4, 8, {"DNa02_R": 4.0}),  # right > left: correct for d180
        "d_static_o0": _rates(3, 4, 8, {}),
        "d_counterphase_o0_v15": _rates(3, 4, 8, {"DNa01_L": 1.0}),
    }
    out = g.gate_d(r, stims, base=2)["v15"]
    assert out["sign_fraction"] == 1.0 and out["fraction"] == 1.0 and out["meets"]
    assert out["asymmetry_hz"]["d_panorama_d180_v15"] == [-4.0] * 3
    r["d_counterphase_o0_v15"] = _rates(3, 4, 8, {"DNa01_L": 9.0})  # beats d0, not d180
    out = g.gate_d(r, stims, base=2)["v15"]
    assert out["sign_fraction"] == 1.0 and out["fraction"] == 0.5 and not out["meets"]


def test_figures_build(g):
    names = {k: f"bc_{k}_lv40ms" for k in g.LOOM_SET}
    r = {n: _rates(2, 4, 8, {"LPLC2_R": float(i)}) for i, n in enumerate(names.values())}
    stims = {
        "d_panorama_d0_v15": _stim({"kind": "panorama", "direction_deg": 0.0}),
        "d_static_o0": _stim({"kind": "static_grating"}),
        "d_counterphase_o0_v15": _stim({"kind": "counterphase_grating"}),
    }
    rd = {n: _rates(2, 4, 8, {}) for n in stims}
    res = {"no-units": {"bc": g.gate_b_c(r, names, 4, 2), "d": g.gate_d(rd, stims, 2)}}
    assert len(g.gate_rows(res)) == 7
    t = np.arange(8) * 0.02
    for theme in ("light", "dark"):
        hyg = {"bc_translate_lv40ms": {"energy_mean_ratio": 0.82, "motion_energy_matched": False},
               "bc_recede_lv40ms": {"energy_mean_ratio": 1.0, "motion_energy_matched": True}}  # fmt: skip
        assert "UNMATCHED" in g.translate_note(hyg) and "(matched)" in g.recede_note(hyg)
        g.fig_gate_table(res, 2, hyg, theme=theme)
        g.fig_timecourses(r, t, [("LPLC2", lambda x: x["LPLC2_R"]), ("A", g.asymmetry)], "x", theme=theme)
        cal = {"grid": [0.01, 0.1], "vpn_rate_hz": [5.0, 30.0], "g_fe": 0.1, "target_hz": 20.0}
        g.fig_g_fe(cal, theme=theme)


def test_gate_table_relay_refuses_existing_files(g, tmp_path):
    """The figures-only entry point reads a run's results.yaml and run card and never overwrites a figure."""
    import yaml

    run = tmp_path / "run"
    run.mkdir()
    (run / "results.yaml").write_text(
        yaml.safe_dump({"run": "d1-x", "gates": {}, "hygiene_through_sampler": {}})
    )
    (run / "run_card.yaml").write_text(yaml.safe_dump({"config": {"trials": 30}}))
    there = tmp_path / "fig" / g.FIG_EXPERIMENT / "d1-x"
    there.mkdir(parents=True)
    (there / "gate_table_relaid.png").write_bytes(b"kept")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        g.main(["--gate-table", str(run), "--fig-root", str(tmp_path / "fig")])
    assert (there / "gate_table_relaid.png").read_bytes() == b"kept"


def test_point_note_follows_the_config_header(g, tmp_path):
    """The operating-point note and the gate-table footer say decided only when the config header names
    the PI decision; any other config is a stand-in."""
    note = g.point_note(REPO / "experiments/D1_gates/gates_abcd_30_registered.yaml")
    assert note.startswith("decided point (PI decision 20 of 2026-10-13)") and "not yet" in note
    assert g.point_note(REPO / "experiments/D1_gates/gates_bcd_30.yaml") == g.STAND_IN
    split = tmp_path / "split.yaml"
    split.write_text("# gates at the operating point of PI decision 13 of\n# 2026-10-12\nseed: 0\n")
    assert "PI decision 13 of 2026-10-12" in g.point_note(split)
    late = tmp_path / "late.yaml"
    late.write_text("seed: 0\n# at the operating point of PI decision 13 of 2026-10-12\n")
    assert g.point_note(late) == g.STAND_IN
