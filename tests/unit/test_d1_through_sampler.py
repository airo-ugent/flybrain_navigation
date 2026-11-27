"""D1 gate (a) through the eye sampler (scripts/run_d1_stimuli.py --through-sampler).

No flyvis and no eye map: the analytic placeholder directions and a W built in memory (nothing is
written under data/). Checks the world-grating geometry, the quadrature shortcut against frames rendered
one at a time, the sampled gratings against the lattice-direct ones, the DSI and ratio bookkeeping and
the coverage report.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from flybrain.frontend.eye_sampler import (
    analytic_directions,
    base_cameras,
    build_sampler,
    eye_tangent_frame,
    tangent_deg,
)
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY, sine_grating
from flybrain.frontend.stimuli import (
    D1StimulusConfig,
    EyePath,
    ThroughSamplerConfig,
    build_set,
    drive,
    grating_dsi,
    grating_name,
    orientation_of,
    path_summary,
    render_quadratures,
    surround_mask,
    world_stimulus,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "run_d1_stimuli.py"
STIMULI = REPO / "experiments" / "D1_gates" / "stimuli.yaml"
SAMPLER_CFG = REPO / "experiments" / "D1_gates" / "through_sampler.yaml"


def _load_script():
    name = "flybrain_scripts_run_d1_stimuli"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def d1():
    return _load_script()


@pytest.fixture(scope="module")
def cfg() -> D1StimulusConfig:
    return D1StimulusConfig.from_yaml(STIMULI)


@pytest.fixture(scope="module")
def lat(cfg):
    return {n: s for n, s in build_set(cfg).items() if s.params["gate"] == "a"}


@pytest.fixture(scope="module")
def setup(d1, cfg, lat):
    """Analytic directions, W in memory, both eyes, all gate (a) orientations at supersample 1."""
    cams = base_cameras()
    dirs = analytic_directions()
    sm = build_sampler(cams, dirs)
    c = LATTICE.central_index
    paths = {}
    orients = sorted({orientation_of(s) for s in lat.values()})
    for eye in ("R", "L"):
        e = ("R", "L").index(eye)
        p = EyePath("analytic", eye, dirs, eye_tangent_frame(dirs.dirs[e, c], eye), sm, cams, 1)
        render_quadratures(p, cfg, orients)
        paths[eye] = p
    return paths


def test_config_validates(d1):
    scfg = ThroughSamplerConfig.from_yaml(SAMPLER_CFG)
    assert scfg.primary == "eyemap.R"
    assert (REPO / scfg.stimuli_config).exists()
    raw = yaml.safe_load(SAMPLER_CFG.read_text())
    for bad in ({"eyes": ["R", "R"]}, {"unknown": 1}, {"direct": ["eyemap", "eyemap"]}, {"eyes": []}):
        with pytest.raises(ValueError):
            ThroughSamplerConfig.model_validate({**raw, **bad})
    assert ThroughSamplerConfig.model_validate({**raw, "direct": []}).direct == ()


@pytest.mark.parametrize("eye", ["R", "L"])
def test_tangent_map_inverts_the_analytic_placement(d1, eye):
    """The world-grating coordinates of the analytic columns are their lattice positions in degrees."""
    dirs = analytic_directions()
    e = ("R", "L").index(eye)
    frame = eye_tangent_frame(dirs.dirs[e, LATTICE.central_index], eye)
    xy = tangent_deg(dirs.dirs[e], frame)
    np.testing.assert_allclose(xy, LATTICE.xy_deg, atol=1e-9)
    assert frame[1][0] > 0  # anterior points forward for both eyes
    assert frame[2][2] > 0.99  # dorsal is up at the equator


def test_frame_rejects_a_pole(d1):
    with pytest.raises(ValueError):
        eye_tangent_frame(np.array([0.0, 0.0, 1.0]), "R")


def test_drive_follows_the_lattice_timeline(d1, lat, cfg):
    g = cfg.gratings
    st = lat[grating_name(g.directions_deg[0], g.speeds_deg_s[0])]
    a, b = drive(st)
    on = st.onset_frame
    assert np.all(a[:on] == 0) and np.all(b[:on] == 0)
    w = 2 * np.pi * st.params["temporal_frequency_hz"]
    np.testing.assert_allclose(a[on:], np.cos(w * st.time[on:]), atol=1e-12)
    np.testing.assert_allclose(b[on:], -np.sin(w * st.time[on:]), atol=1e-12)
    a_s, b_s = drive(lat["a_static_o0"])
    assert np.all(a_s[on:] == 1) and np.all(b_s == 0)
    _, b_c = drive(lat["a_counterphase_o0_v30"])
    assert np.all(b_c == 0)


@pytest.mark.parametrize("name", ["a_grating_d45_v60", "a_counterphase_o90_v15", "a_static_o0"])
def test_quadrature_frames_equal_frames_rendered_one_at_a_time(d1, setup, lat, cfg, name):
    p = setup["R"]
    st = lat[name]
    world = world_stimulus(st, p)
    for k in (st.onset_frame - 1, st.onset_frame, st.onset_frame + 7, st.onset_frame + 33):
        np.testing.assert_allclose(world.frames[k], d1.single_frame(st, p, cfg, k), atol=2e-6)  # float32


def test_sampled_grating_matches_the_lattice_grating(d1, setup, lat, cfg):
    """Analytic directions: the sampled grating is the lattice grating, blurred by the 5 deg kernel."""
    p = setup["R"]
    name = grating_name(0, 30)
    st = lat[name]
    world = world_stimulus(st, p)
    k = st.onset_frame + 10
    inner = ~surround_mask(cfg.aperture_deg - 10.0) & p.covered
    ws, ls = world.frames[k][inner] - GREY, st.frames[k][inner] - GREY
    assert np.corrcoef(ws, ls)[0, 1] > 0.98
    gain = float(ws @ ls / (ls @ ls))
    assert 0.8 < gain < 1.0  # a Gaussian of 5 deg FWHM passes about 0.9 of a 30 deg period
    assert np.all(world.frames[: st.onset_frame] == np.float32(GREY))
    outside = surround_mask(cfg.aperture_deg + 10.0)
    np.testing.assert_allclose(world.frames[k][outside], GREY, atol=1e-6)
    assert np.all(world.frames[k][~p.covered] == np.float32(GREY))
    assert world.params["n_stim_frames"] == st.params["n_stim_frames"]


def test_left_eye_mirrors_the_right(d1, setup, lat):
    paths = setup
    st = lat[grating_name(90, 30)]
    wr = world_stimulus(st, paths["R"]).frames[st.onset_frame + 5]
    wl = world_stimulus(st, paths["L"]).frames[st.onset_frame + 5]
    both = paths["R"].covered & paths["L"].covered
    assert np.corrcoef(wr[both], wl[both])[0, 1] > 0.995


def _synthetic_volts(lat, cfg, pref_deg: float, gain: float, sel: float) -> dict[str, np.ndarray]:
    """(8 types, frames, 721) traces: a step after onset of size gain (1 + sel cos(dir - pref))."""
    out = {}
    for n, st in lat.items():
        v = np.zeros((8, st.n_frames, 721), dtype=np.float32)
        d = st.params.get("direction_deg", 0.0)
        amp = gain * (1 + sel * np.cos(np.radians(d - pref_deg)))
        if st.params["kind"] != "sine_grating":
            amp = 0.1 * gain
        v[:, st.onset_frame + 30 :, :] = amp
        out[n] = v
    return out


def test_dsi_and_ratio_bookkeeping(d1, lat, cfg):
    types = cfg.readouts.direction_selective
    region = LATTICE.radius <= 2
    sums, tabs = {}, {}
    for key, sel in (("lattice", 0.8), ("eyemap.R", 0.4), ("analytic.R", 0.8)):
        volts = _synthetic_volts(lat, cfg, 90.0, 1.0, sel)
        tabs[key] = grating_dsi(cfg, lat, volts, cfg.dt_s)
        sums[key] = path_summary(tabs[key], cfg, lat, volts, cfg.dt_s)
        sums[key]["centre_region"] = d1.centre_region(tabs[key], region, cfg.readouts.direction_selective)
    assert tabs["lattice"]["dsi"].shape == (8, 3, 721)
    np.testing.assert_allclose(sums["lattice"]["median_speed_averaged_dsi"], 0.4, atol=1e-6)  # sel / 2
    v = d1.gate_a_verdict(sums, "eyemap.R", 0.8, types)
    assert v["primary"] == "eyemap.R"
    np.testing.assert_allclose(v["ratio_of_medians"], 0.5, atol=1e-6)
    assert not v["meets_fraction"]
    assert v["paths"]["analytic.R"]["meets_fraction"]
    np.testing.assert_allclose(v["paths"]["analytic.R"]["ratio_of_medians"], 1.0, atol=1e-6)
    assert all(
        abs(x) < 1e-6 for row in v["paths"]["eyemap.R"]["preferred_shift_deg"].values() for x in row.values()
    )
    ctrl = sums["lattice"]["controls"]["T4a"]["30"]
    assert ctrl["above_both_controls"]
    assert "lattice-direct" in v["status"]


def test_lattice_geometry_and_coverage(d1, setup, cfg):
    p = setup["R"]
    geo = d1.lattice_geometry(p)
    assert geo["n_neighbours"] == 6
    np.testing.assert_allclose(geo["spacing_deg"], 5.8, atol=1e-6)
    np.testing.assert_allclose(geo["rotation_deg"], 0.0, atol=1e-6)
    cov = d1.path_coverage(p, cfg, LATTICE.radius <= 2)
    assert cov["centre"]["covered"]
    assert cov["columns_in_aperture"] == cov["columns_in_lattice_aperture_lattice_direct"]  # analytic
    assert (
        cov["columns_in_aperture_covered"] + len(cov["columns_in_aperture_unreached"])
        == cov["columns_in_aperture"]
    )
    assert sum(cov["columns_in_aperture_by_camera"].values()) == cov["columns_in_aperture_covered"]
    by_cam = cov["columns_in_aperture_by_camera"]
    assert max(by_cam, key=by_cam.get) == "C04"  # right eye centred at azimuth -70 deg
    np.testing.assert_allclose(sum(cov["aperture_weight_share_by_camera"].values()), 1.0, atol=1e-9)
    assert cov["aperture_pixels_used_by_camera"]["C03"] == 0  # no weight from the left camera on eye R
    assert cov["aperture_pixels_by_camera"]["C03"] > 0  # though its 200 deg field reaches the aperture
    assert cov["aperture_pixels_used_by_camera"]["C04"] > 1000
    assert cov["centre_region_covered"] == "19 of 19"


@pytest.mark.parametrize("eye", ["R", "L"])
def test_direct_path_on_analytic_directions_is_the_lattice_stimulus(d1, lat, cfg, eye):
    """Without the sampler, the analytic directions give back the lattice gratings, point-sampled."""
    dirs = analytic_directions()
    e = ("R", "L").index(eye)
    p = EyePath("analytic", eye, dirs, eye_tangent_frame(dirs.dirs[e, LATTICE.central_index], eye))
    assert p.key == "analytic-direct." + eye
    assert p.covered.all()
    render_quadratures(p, cfg, sorted({orientation_of(s) for s in lat.values()}))  # nothing rendered
    for name in ("a_grating_d45_v60", "a_grating_d180_v15"):
        st = lat[name]
        pr = st.params
        n_post = st.n_frames - st.onset_frame - pr["n_stim_frames"]
        point = sine_grating(  # the same grating without the lattice's 19-point anti-aliasing
            pr["direction_deg"], pr["speed_deg_s"], pr["period_deg"], pr["contrast"],
            pr["n_stim_frames"] * st.dt, st.onset_frame * st.dt, n_post * st.dt, st.dt,
            pr["aperture_deg"], supersample=False,
        )  # fmt: skip
        world = world_stimulus(st, p)
        np.testing.assert_allclose(world.frames, point.frames, atol=2e-6)
        k = st.onset_frame + 7
        np.testing.assert_allclose(d1.single_frame(st, p, cfg, k), point.frames[k], atol=2e-6)
    for name in ("a_grating_d45_v60", "a_counterphase_o90_v15", "a_static_o0"):
        st = lat[name]
        world = world_stimulus(st, p)
        assert np.abs(world.frames - st.frames).max() < 0.03  # point samples against 19-point cells
        on = slice(st.onset_frame, st.onset_frame + st.params["n_stim_frames"])
        assert np.corrcoef(world.frames[on].ravel(), st.frames[on].ravel())[0, 1] > 0.999
    assert "no sampler" in world_stimulus(lat["a_static_o0"], p).params["path"]


def test_verdict_against_the_direct_path(d1, lat, cfg):
    """Sampler alone = sampler path / direct path; directions alone = direct path / lattice."""
    types = cfg.readouts.direction_selective
    region = LATTICE.radius <= 2
    sums = {}
    for key, sel in (("lattice", 0.8), ("eyemap.R", 0.4), ("eyemap-direct.R", 0.45), ("analytic.R", 0.8)):
        volts = _synthetic_volts(lat, cfg, 90.0, 1.0, sel)
        tab = grating_dsi(cfg, lat, volts, cfg.dt_s)
        sums[key] = path_summary(tab, cfg, lat, volts, cfg.dt_s)
        sums[key]["centre_region"] = d1.centre_region(tab, region, types)
    v = d1.gate_a_verdict(sums, "eyemap.R", 0.8, types)
    np.testing.assert_allclose(v["ratio_of_medians"], 0.5, atol=1e-6)  # against the lattice, unchanged
    ad = v["paths"]["eyemap.R"]["against_direct"]
    assert ad["reference"] == "eyemap-direct.R"
    np.testing.assert_allclose(ad["ratio_of_medians"], 0.4 / 0.45, atol=1e-6)
    assert ad["meets_fraction"]
    se = v["sampler_effect"]
    np.testing.assert_allclose(se["ratio_of_medians"], 0.4 / 0.45, atol=1e-6)
    np.testing.assert_allclose(se["directions_effect_ratio_of_medians"], 0.45 / 0.8, atol=1e-6)
    np.testing.assert_allclose(se["ratio_of_medians"] * se["directions_effect_ratio_of_medians"], 0.5)
    assert "against_direct" not in v["paths"]["analytic.R"]  # no analytic-direct path in this run
    assert "against_direct" not in v["paths"]["eyemap-direct.R"]
    assert "sampler alone" in v["status"]
    for theme in ("light", "dark"):
        assert len(d1.fig_sampler_dsi(sums, v, types, theme).axes) == 3
