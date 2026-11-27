"""D1 gate stimuli (flybrain.frontend.stimuli): registered set, hygiene controls and readout helpers.

Pure numpy; no flyvis. Hygiene follows docs/04 section 1.9 item 5: frame locking, fixed grey surround,
matched luminance (dimming disc) and matched motion energy (translating disc).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from flybrain.frontend.flyvis_wrapper import pin
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY, looming_disc, sine_grating
from flybrain.frontend.stimuli import (
    FULL_FIELD_DEG,
    D1StimulusConfig,
    baseline_delta,
    build_set,
    counterphase_grating,
    field_sum,
    grating_control_hygiene,
    grating_name,
    lc4_feed_map,
    lplc2_feed_map,
    luminance,
    motion_energy,
    outward_weights,
    panorama_name,
    static_grating,
    stimulus_sha256,
    surround_mask,
    translating_disc,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "experiments" / "D1_gates" / "stimuli.yaml"

FLYVIS_TYPES = [
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "R7",
    "R8",
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
    "Lawf1",
    "Lawf2",
    "Am",
    "C2",
    "C3",
    "CT1(Lo1)",
    "CT1(M10)",
    "Mi1",
    "Mi2",
    "Mi3",
    "Mi4",
    "Mi9",
    "Mi10",
    "Mi11",
    "Mi12",
    "Mi13",
    "Mi14",
    "Mi15",
    "T1",
    "T2",
    "T2a",
    "T3",
    "T4a",
    "T4b",
    "T4c",
    "T4d",
    "T5a",
    "T5b",
    "T5c",
    "T5d",
    "Tm1",
    "Tm2",
    "Tm3",
    "Tm4",
    "Tm5Y",
    "Tm5a",
    "Tm5b",
    "Tm5c",
    "Tm9",
    "Tm16",
    "Tm20",
    "Tm28",
    "Tm30",
    "TmY3",
    "TmY4",
    "TmY5a",
    "TmY9",
    "TmY10",
    "TmY13",
    "TmY14",
    "TmY15",
    "TmY18",
]  # the 65 types of the pinned member (flybrain.frontend.flyvis_wrapper.model)


@pytest.fixture(scope="module")
def cfg() -> D1StimulusConfig:
    return D1StimulusConfig.from_yaml(CONFIG)


@pytest.fixture(scope="module")
def stims(cfg: D1StimulusConfig):
    return build_set(cfg)


def test_config_validates_and_names_resolve(cfg, stims):
    assert cfg.dt_s == pin.NATIVE_DT_S
    assert cfg.dsi_threshold_fraction == 0.8  # docs/04 E1 (a)
    ro = cfg.readouts
    for t in ro.direction_selective + ro.lplc2_feed + ro.lc4_feed + ro.lc4_feed_candidates:
        assert t in FLYVIS_TYPES, t
    assert set(ro.direction_selective) == {f"T{k}{d}" for k in (4, 5) for d in "abcd"}
    assert set(cfg.movies.stimuli) <= set(stims)
    assert (REPO / cfg.reference_golden).exists()


def test_config_rejects_other_step_and_unknown_keys():
    raw = yaml.safe_load(CONFIG.read_text())
    with pytest.raises(ValueError):
        D1StimulusConfig.model_validate({**raw, "dt_s": 0.01})
    with pytest.raises(ValueError):
        D1StimulusConfig.model_validate({**raw, "surprise": 1})
    orphan = {**raw["gratings"], "control_orientations_deg": [*raw["gratings"]["directions_deg"], 7.5]}
    with pytest.raises(ValueError, match="not among directions_deg"):
        D1StimulusConfig.model_validate({**raw, "gratings": orphan})
    one_frame = {**raw["panoramas"], "duration_s": raw["dt_s"]}
    with pytest.raises(ValueError, match="fewer than two frames"):
        D1StimulusConfig.model_validate({**raw, "panoramas": one_frame})


def test_registered_set_covers_gates_a_to_d(cfg, stims):
    g = cfg.gratings
    for d in g.directions_deg:
        for v in g.speeds_deg_s:
            assert stims[grating_name(d, v)].params["gate"] == "a"
    assert len(g.directions_deg) == 8 and len(g.speeds_deg_s) == 3
    for d in cfg.panoramas.directions_deg:
        for v in cfg.panoramas.speeds_deg_s:
            assert stims[panorama_name(d, v)].params["full_field"]
    kinds = {s.params["kind"] for s in stims.values()}
    assert {"looming_disc_loom", "looming_disc_recede", "looming_disc_dim", "translating_disc"} <= kinds
    assert {"static_grating", "counterphase_grating", "panorama"} <= kinds
    for s in stims.values():
        assert s.params["role"] in ("test", "control")
        assert s.params["gate"] in ("a", "b", "c", "d")
        if s.params["role"] == "control":
            assert s.params["controls"]
        assert s.frames.dtype == np.float32 and s.frames.shape[1] == 721
        assert s.frames.min() >= 0.0 and s.frames.max() <= 1.0
        assert s.dt == pin.NATIVE_DT_S


def test_gate_a_gratings_equal_the_wrapper_golden_stimuli(cfg, stims):
    """Gate (a) uses exactly the gratings of the flyvis wrapper's golden, so its DSI is comparable."""
    g = np.load(REPO / cfg.reference_golden, allow_pickle=False)
    s = stims[grating_name(0.0, 15.0)]
    ref = sine_grating(0.0, 15.0, period_deg=float(g["period_deg"]), contrast=1.0, duration_s=2.0, pre_s=0.5)
    np.testing.assert_array_equal(s.frames, ref.frames)
    assert s.onset_frame == int(g["onset_frame"])
    assert s.params["n_stim_frames"] == int(g["n_stim_frames"])


def test_grey_surround_and_lead_in(stims):
    for name, s in stims.items():
        assert np.all(s.frames[: s.onset_frame] == GREY), name
        if s.params["gate"] == "d":
            assert s.params["full_field"] and s.params["aperture_deg"] == FULL_FIELD_DEG
            continue
        out = surround_mask(float(s.params["aperture_deg"]))
        assert out.sum() > 0
        assert np.all(s.frames[:, out] == GREY), name


def test_frame_locking_is_deterministic(cfg, stims):
    again = build_set(cfg)
    for n, s in stims.items():
        assert stimulus_sha256(s) == stimulus_sha256(again[n]), n
    # constant phase step: a drifting grating repeats exactly after one temporal period
    s = stims[grating_name(90.0, 30.0)]
    period = round(1 / (s.params["temporal_frequency_hz"] * s.dt))
    k = s.onset_frame + 3
    np.testing.assert_allclose(s.frames[k], s.frames[k + period], atol=1e-5)


def test_static_and_counterphase_controls():
    st = static_grating(0.0)
    on = st.onset_frame
    assert np.all(st.frames[on:] == st.frames[on])  # no motion
    assert motion_energy(st.frames)[on + 1 :].max() == 0.0
    drift = sine_grating(0.0, 30.0)
    cp = counterphase_grating(0.0, 2.5)  # 0.4 s period: a quarter period is 5 frames
    np.testing.assert_allclose(cp.frames[on], drift.frames[on], atol=1e-6)  # same onset pattern
    inside = ~surround_mask(cp.params["aperture_deg"])
    assert np.all(np.abs(cp.frames[on:, inside].mean(axis=1) - GREY) < 0.03)  # luminance at grey
    # a standing wave: frame at a quarter period is flat grey inside the aperture
    q = on + 5
    np.testing.assert_allclose(cp.frames[q], GREY, atol=1e-6)
    # cp(x, t) is symmetric in time about each zero crossing (no net direction)
    np.testing.assert_allclose(cp.frames[q - 3], cp.frames[q + 3] * -1 + 2 * GREY, atol=1e-5)
    with pytest.raises(ValueError):
        counterphase_grating(0.0, 30.0)  # at the frame Nyquist limit


def test_dimming_matches_loom_luminance(stims):
    loom, dim = stims["bc_loom_lv40ms"], stims["bc_dim_lv40ms"]
    np.testing.assert_allclose(luminance(dim.frames), luminance(loom.frames), atol=1e-3)
    assert np.all(np.diff(luminance(loom.frames)[loom.onset_frame :]) <= 1e-6)


def test_translating_disc_matches_loom_motion_energy(stims):
    loom, tr = stims["bc_loom_lv40ms"], stims["bc_translate_lv40ms"]
    e_l, e_t = motion_energy(loom.frames), motion_energy(tr.frames)
    assert tr.params["n_energy_capped"] == 0
    assert np.all(np.abs(e_t - e_l) <= 0.15 + 0.02 * e_l)
    assert e_t.sum() == pytest.approx(e_l.sum(), rel=0.03)
    # it moves monotonically along its direction and never changes size
    path = np.array([p for p in tr.params["path_deg"] if p is not None])
    assert np.all(np.diff(path) >= 0)
    # fixed size: once fully inside and stationary (the loom's hold), the dark area stays constant
    n_hold = loom.params["n_hold_frames"]
    dark = (tr.frames[-n_hold:] < 0.25).sum(axis=1)
    assert np.all(dark == dark[0]) and dark[0] > 0


def test_receding_disc_matches_loom_summed_motion_energy(stims):
    loom, rec = stims["bc_loom_lv40ms"], stims["bc_recede_lv40ms"]
    on = loom.onset_frame
    assert rec.params["kind"] == "looming_disc_recede" and not rec.params["energy_capped"]
    assert motion_energy(rec.frames).sum() == pytest.approx(motion_energy(loom.frames).sum(), rel=0.01)
    assert rec.params["energy_total_ratio"] == pytest.approx(1.0, abs=0.01)
    old = looming_disc("recede")  # the unmatched form: about twice the loom's energy
    assert motion_energy(old.frames).sum() > 1.9 * motion_energy(loom.frames).sum()
    # it keeps the receding course: sizes never grow, it ends at the loom's first size, same contrast
    sizes = np.array(rec.params["size_deg"][on:])
    assert np.all(np.diff(sizes) <= 0) and sizes[-1] == loom.params["size_deg"][on]
    assert loom.params["start_deg"] < rec.params["start_size_deg"] < loom.params["max_deg"]
    np.testing.assert_array_equal(rec.frames[on:][sizes < sizes[0]], loom.frames[on:][::-1][sizes < sizes[0]])
    assert rec.frames.min() == loom.frames.min()
    np.testing.assert_array_equal(rec.frames[:on], loom.frames[:on])


def test_translating_disc_caps_unreachable_energy():
    loom = looming_disc("loom")
    tr = translating_disc(loom, diameter_deg=8.0)
    assert tr.params["n_energy_capped"] > 0


def test_motion_energy_and_luminance_definitions():
    f = np.full((3, 721), GREY, dtype=np.float32)
    f[1, :10] = 0.0
    np.testing.assert_allclose(luminance(f), [0.0, -5.0, 0.0])
    np.testing.assert_allclose(motion_energy(f), [0.0, 5.0, 5.0])


def test_outward_weights_point_away_from_centre():
    types = ("T4a", "T4b", "T4c", "T4d")
    w = outward_weights(types)
    xy = LATTICE.xy_deg
    right = np.flatnonzero((xy[:, 0] > 20) & (np.abs(xy[:, 1]) < 3))
    up = np.flatnonzero((xy[:, 1] > 20) & (np.abs(xy[:, 0]) < 3))
    # columns right of centre weight T4b (prefers 0 deg, outward there); above, T4c (90 deg)
    assert np.all(w[1, right] > 0.99) and np.all(w[0, right] == 0)
    assert np.all(w[2, up] > 0.99) and np.all(w[3, up] == 0)
    assert np.all(w[:, LATTICE.central_index] == 0)
    win = outward_weights(types, inward=True)
    assert np.all(win[0, right] > 0.99) and np.all(win[1, right] == 0)
    with pytest.raises(ValueError):
        outward_weights(("Tm1",))


def test_readout_maps():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(2, 6, 721)).astype(np.float32)
    v[:, :3] = 0.25
    dv = baseline_delta(v, onset_frame=3)
    assert np.all(dv[:, :3] == 0)
    w = outward_weights(("T4a", "T5b"))
    m = lplc2_feed_map(dv, w)
    expect = (np.clip(dv, 0, None) * w[:, None, :]).sum(axis=0)
    np.testing.assert_allclose(m, expect, rtol=1e-6)
    v2 = v.copy()
    v2[0, :, :5] = np.nan  # a type with fewer columns (Lawf1/Lawf2 style)
    lc = lc4_feed_map(baseline_delta(v2, 3))
    assert np.all(np.isfinite(lc))
    assert field_sum(lc).shape == (6,)
    mask = np.zeros(721, dtype=bool)
    mask[:10] = True
    np.testing.assert_allclose(field_sum(lc, mask), lc[:, :10].sum(axis=1), rtol=1e-6)
    with pytest.raises(ValueError):
        baseline_delta(v, 0)


def test_grating_controls_record_that_they_are_not_energy_matched(cfg, stims):
    h = grating_control_hygiene(cfg, stims)
    assert set(h) == {
        n for n, s in stims.items() if s.params.get("kind") in ("static_grating", "counterphase_grating")
    }
    cp = h["a_counterphase_o0_v30"]["against"]["a_grating_d0_v30"]
    assert cp["energy_mean_ratio"] == pytest.approx(0.585, abs=0.01) and not cp["motion_energy_matched"]
    assert (
        cp["luminance_modulation"] == pytest.approx(0.0, abs=1e-6) and cp["test_luminance_modulation"] > 0.01
    )
    st = h["a_static_o0"]
    assert len(st["against"]) == len(cfg.gratings.speeds_deg_s)
    assert all(r["energy_mean_ratio"] == 0.0 for r in st["against"].values())
    assert "not matched" in h["d_counterphase_o0_v30"]["summary"]
    assert set(h["d_counterphase_o0_v30"]["against"]) == {"d_panorama_d0_v30"}


def test_config_hash_is_canonical(cfg):
    assert len(cfg.config_hash()) == 64
    assert cfg.config_hash() == D1StimulusConfig.model_validate(cfg.model_dump()).config_hash()
    assert cfg.config_hash() != cfg.model_copy(update={"run_id": "other"}).config_hash()


def _d1_script():
    import importlib.util
    import sys

    name = "flybrain_scripts_run_d1_stimuli"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_d1_stimuli.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_d1_run_card_carries_the_d1_config_and_hash(cfg):
    d1 = _d1_script()
    card = d1.d1_run_card(cfg, {"member": "flow/0000/000"}, "D1 test", cfg.model_dump(mode="json"))
    assert card.provenance.config_hash == cfg.config_hash()
    assert card.config == cfg.model_dump(mode="json")
    assert card.engine == "flyvis flow/0000/000" and card.dt == pytest.approx(20.0)
    assert card.identity.paper == "A" and card.identity.run_id == cfg.run_id
    assert card.tags()["provenance.config_hash"] == cfg.config_hash()


def test_d1_qrtf_and_gate_a_wording(cfg):
    d1 = _d1_script()
    q = d1.frontend_qrtf([{"wall_s": 4.0, "n_stimuli": 8.0, "model_s": 2.0}])
    assert q["qrtf_batched"] == pytest.approx(2.0) and q["qrtf_per_stimulus"] == pytest.approx(0.25)
    types, speeds = cfg.readouts.direction_selective, cfg.gratings.speeds_deg_s
    a = {
        "dsi": np.full((len(types), len(speeds)), 0.3),
        "threshold": 0.24,
        "median": 0.3,
        "max_diff": 0.0,
        "golden_reproduced": True,
    }
    title = d1.fig_dsi(a, types, speeds, "light").axes[0].get_title(loc="left")
    assert "PASS" not in title and "FAIL" not in title
    assert "golden reproduced" in title and "gate (a) not run" in title
    hyg = {"a_counterphase_o0_v30": {"against": {"g": {"energy_mean_ratio": 0.58}}}}
    note = d1.control_note(hyg, "a", 30.0)
    assert "58% of the drifting grating's motion energy, not matched" in note
