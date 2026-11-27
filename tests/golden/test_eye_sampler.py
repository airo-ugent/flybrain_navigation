"""Eye-sampler goldens (docs/06 section 5; docs/05 sections 2.3 and 2.6).

Each property runs on the analytic placeholder directions (always) and on the eye-map directions when
the GPL-3.0 eye map has been downloaded (never committed; regenerated at run time). Only analytic values
are stored: tests/golden/goldens/eye_sampler/analytic.json, regenerated with
FLYBRAIN_REGENERATE_GOLDENS=1 in a reviewed pull request.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from flybrain.frontend.eye_sampler import (
    SamplerParams,
    analytic_directions,
    base_cameras,
    build_sampler,
    coverage_at,
    eyemap_available,
    eyemap_directions,
    point_source,
    render,
    rotated,
    rotation_between,
    smooth_random_scene,
    sph,
)
from flybrain.frontend.eye_sampler.sampler import angle_between
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE

GOLDEN = Path(__file__).parent / "goldens" / "eye_sampler" / "analytic.json"
SOURCES = [
    "analytic",
    pytest.param("eyemap", marks=pytest.mark.skipif(not eyemap_available(), reason="eye map not downloaded")),
]
# Point-source targets (azimuth, elevation) for the right eye; mirrored for the left. They span the front
# camera, both seams of the right camera, the right and rear cameras, and high and low elevations.
TARGETS = [(0, 0), (-20, 30), (-45, 0), (-45, -40), (-70, 0), (-90, 50), (-90, -55), (-135, 10), (-140, -30)]
GOLDEN_SCENE_SEED = 11
LOOKUP = {(int(u), int(v)): i for i, (u, v) in enumerate(zip(LATTICE.u, LATTICE.v, strict=True))}


def _directions(src: str):
    return analytic_directions() if src == "analytic" else eyemap_directions()


@pytest.fixture(scope="module", params=SOURCES)
def setup(request):
    d = _directions(request.param)
    return request.param, d, build_sampler(directions=d)


def _target_columns(d, sm) -> list[tuple[int, int]]:
    out = []
    for e in range(2):
        sign = 1 if e == 0 else -1
        for az, el in TARGETS:
            t = sph(np.array(sign * az, dtype=float), np.array(el, dtype=float))
            ang = np.where(sm.covered[e], angle_between(d.dirs[e], t), np.inf)
            c = int(np.argmin(ang))
            if np.degrees(ang[c]) < 4.0:
                out.append((e, c))
    return out


def test_point_source_drives_expected_column(setup):
    src, d, sm = setup
    cols = _target_columns(d, sm)
    assert len(cols) >= 12, f"{src}: only {len(cols)} target columns are covered"
    for e, c in cols:
        p = sm.sample(render(point_source(d.dirs[e, c]), supersample=4))
        resp = np.where(sm.covered[e], p[e], -np.inf)
        assert int(np.argmax(resp)) == c, f"{src} eye {e} column {c}: peak at {int(np.argmax(resp))}"
        others = np.sort(resp)[-2]
        assert others < 0.5 * resp[c]
        # the other eye's columns see the source only where the eyes overlap
        assert np.all(p[1 - e][sm.covered[1 - e]] <= resp[c] + 1e-12)


def _neighbour(j: int, step: tuple[int, int]) -> int | None:
    return LOOKUP.get((int(LATTICE.u[j]) + step[0], int(LATTICE.v[j]) + step[1]))


@pytest.mark.parametrize("step", [(0, 1), (-1, 0)], ids=["+v", "-u"])
def test_rotation_by_one_column_shifts_pattern_by_one_column(setup, step):
    src, d, sm = setup
    scene = smooth_random_scene(3)
    p0 = sm.sample(render(scene, supersample=2))
    # A rigid rotation maps a regular lattice onto itself only locally; the measured eye map is less
    # regular than the placeholder (interommatidial angles vary), hence its looser per-patch bounds.
    corr_min, ratio_max = (0.99, 0.2) if src == "analytic" else (0.97, 0.4)
    ratios: list[float] = []
    for e in range(2):
        for anchor in [(0, 0), (5, -3), (-6, 6), (3, 8), (-8, 2)]:
            c0 = LOOKUP[anchor]
            n0 = _neighbour(c0, step)
            if n0 is None or not (sm.covered[e, c0] and sm.covered[e, n0]):
                continue
            p1 = sm.sample(
                render(rotated(scene, rotation_between(d.dirs[e, c0], d.dirs[e, n0])), supersample=2)
            )
            near = np.abs(LATTICE.u - LATTICE.u[c0]) + np.abs(LATTICE.v - LATTICE.v[c0]) <= 4
            js = [j for j in np.flatnonzero(near) if sm.covered[e, j]]
            pairs = [(j, n) for j in js if (n := _neighbour(j, step)) is not None and sm.covered[e, n]]
            a = np.array([p0[e, j] for j, _ in pairs])
            shifted = np.array([p1[e, n] for _, n in pairs])
            unshifted = np.array([p1[e, j] for j, _ in pairs])
            rms_shift = np.sqrt(np.mean((a - shifted) ** 2))
            rms_none = np.sqrt(np.mean((a - unshifted) ** 2))
            assert len(pairs) >= 25
            assert np.corrcoef(a, shifted)[0, 1] > corr_min, f"{src} eye {e} anchor {anchor}"
            assert rms_shift < ratio_max * rms_none, (
                f"{src} eye {e} anchor {anchor}: {rms_shift} vs {rms_none}"
            )
            ratios.append(rms_shift / rms_none)
    assert len(ratios) >= 6
    assert np.median(ratios) < 0.2


def test_seams_show_no_gap_or_double_count(setup):
    src, d, sm = setup
    a = sm.assignment
    np.testing.assert_allclose(a.sum(-1)[d.valid], 1.0, atol=1e-12)
    assert np.all((a > 0).sum(-1) <= 2)
    _, el = d.azimuth_elevation_deg()
    band = d.valid & (np.abs(el) < 40)
    seam = band & (a.max(-1) < 1.0)
    assert seam.sum() >= 40, f"{src}: {seam.sum()} feathered columns"
    # kernel mass relative to a full kernel: 1 everywhere in the band, seams included (a gap would
    # dip towards 0, a double count rise towards 2)
    assert np.all(np.abs(sm.coverage[band] - 1.0) < 0.01)
    # a smooth ramp scene is reproduced across the seams without steps
    g = np.array([0.3, -0.5, 0.2])
    p = sm.sample(render(lambda x: 0.5 + 0.2 * (x @ g), supersample=3))
    expected = 0.5 + 0.2 * (d.dirs @ g)
    err = np.abs(p - expected)
    assert err[band].max() < 0.003
    assert err[seam].max() < 0.003


def test_no_camera_sampled_beyond_88_deg(setup):
    _, d, sm = setup
    cams = base_cameras()
    dropped = build_sampler(directions=d, params=SamplerParams(dropped=("C01",)))
    worst = {}
    for variant in (sm, dropped):
        for cam in cams:
            w = variant.W[cam.cam_id].tocoo()
            if w.nnz == 0:
                continue
            rays = cam.model.pixel_rays().reshape(-1, 3)[np.unique(w.col)]
            worst[(id(variant), cam.cam_id)] = np.degrees(np.arccos(np.clip(rays[:, 2], -1, 1))).max()
    assert max(worst.values()) <= 88.0
    # with C01 lost, its neighbours reach 88 deg (docs/05 2.8), so the cut binds
    assert max(v for (i, k), v in worst.items() if i == id(dropped) and k in ("C03", "C04")) > 85.0
    assert dropped.W["C01"].nnz == 0


def test_masked_pixels_carry_zero_weight(setup):
    _, d, sm = setup
    rng = np.random.default_rng(5)
    cams = list(base_cameras())
    masks = [rng.uniform(size=(150, 240)) < 0.3 for _ in cams]
    masks[1][:, :120] = True  # half of the rear camera
    masked = build_sampler(tuple(c.with_mask(m) for c, m in zip(cams, masks, strict=True)), d)
    frames = rng.uniform(size=(4, 150, 240))
    out = masked.sample(frames)
    for j, cam in enumerate(cams):
        w = masked.W[cam.cam_id].tocsc()
        col_weight = np.asarray(abs(w).sum(axis=0)).ravel()
        assert np.all(col_weight[masks[j].ravel()] == 0.0)
        assert np.any(col_weight[~masks[j].ravel()] > 0)
    # changing masked pixels changes nothing
    noisy = frames.copy()
    for j in range(4):
        noisy[j][masks[j]] = rng.uniform(size=masks[j].sum()) * 100
    np.testing.assert_array_equal(masked.sample(noisy), out)
    # an all-masked camera leaves its columns at grey unless the feather reaches a neighbour
    full = [np.zeros((150, 240), bool)] * 4
    full[2] = np.ones((150, 240), bool)
    lost = build_sampler(tuple(c.with_mask(m) for c, m in zip(cams, full, strict=True)), d)
    only_c03 = (sm.assignment[..., 2] == 1.0) & sm.covered
    assert not lost.covered[only_c03].any()
    assert np.all(lost.sample(frames)[only_c03] == lost.params.grey)
    assert lost.coverage_unmasked[only_c03].min() > 0.5


def test_elevation_coverage_before_mask():
    """About +/-68 deg at the boresights and +/-63 deg at the seams (docs/05 2.6)."""
    els = np.arange(55.0, 75.0, 0.1)
    limits = {}
    for az in (0, 45, 90, 135, 180, -135, -90, -45):
        for sign in (1, -1):
            f = coverage_at(sph(np.full(els.shape, float(az)), sign * els))
            assert f[0] > 0.5 and f[-1] < 0.5
            limits[(az, sign)] = els[np.argmax(f < 0.5)]
    bores = [v for (az, _), v in limits.items() if az % 90 == 0]
    seams = [v for (az, _), v in limits.items() if az % 90 != 0]
    assert min(bores) >= 67.0 and max(bores) <= 69.0
    assert min(seams) >= 62.0 and max(seams) <= 64.0


def test_dropped_camera_leaves_a_narrow_wedge():
    """docs/05 2.8: about +/-2 deg at the horizon around a lost boresight."""
    az = np.arange(-10.0, 10.01, 0.1)
    f = coverage_at(sph(az, np.zeros_like(az)), params=SamplerParams(dropped=("C01",)))
    blind = az[f < 0.5]
    assert blind.size and blind.min() > -4.0 and blind.max() < 4.0
    assert blind.min() < -1.0 and blind.max() > 1.0


def test_covered_columns(setup):
    _, d, sm = setup
    n = sm.covered.sum(axis=1)
    assert n[0] == n[1]  # mirror-symmetric eyes and camera layout
    assert n[0] >= 600
    assert np.all(sm.covered <= d.valid)


def _golden_payload(sm, d) -> dict:
    p = sm.sample(render(smooth_random_scene(GOLDEN_SCENE_SEED), supersample=2))
    return {
        "note": "analytic placeholder directions only; nothing from the GPL eye map",
        "directions_source": d.source,
        "directions_sha256": _rounded_sha256(d),
        "calibration_sha256": sm.calibration_sha256,
        "w_sha256_informational": sm.sha256(),
        "params": sm.params.as_dict(),
        "nnz": {k: int(w.nnz) for k, w in sm.W.items()},
        "covered_per_eye": [int(x) for x in sm.covered.sum(axis=1)],
        "covered_mask": sm.covered.astype(int).tolist(),
        "scene_seed": GOLDEN_SCENE_SEED,
        "scene_columns": np.round(p, 12).tolist(),
    }


def _rounded_sha256(d) -> str:
    """Directions hashed at 1e-10, so the last bit of the platform's trigonometry does not count."""
    dirs = np.round(np.where(d.valid[..., None], d.dirs, 0.0), 10) + 0.0  # + 0.0 folds -0.0 into 0.0
    h = hashlib.sha256(np.ascontiguousarray(dirs, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(d.valid, dtype=np.uint8).tobytes())
    return h.hexdigest()


def test_analytic_golden_values(regenerate_goldens):
    d = analytic_directions()
    sm = build_sampler(directions=d)
    payload = _golden_payload(sm, d)
    if regenerate_goldens or not GOLDEN.exists():
        if not regenerate_goldens:
            pytest.fail(f"{GOLDEN} missing; regenerate with FLYBRAIN_REGENERATE_GOLDENS=1")
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(payload, indent=1) + "\n")
    ref = json.loads(GOLDEN.read_text())
    assert ref["directions_sha256"] == payload["directions_sha256"]
    assert ref["calibration_sha256"] == payload["calibration_sha256"]
    assert ref["params"] == payload["params"]
    assert ref["nnz"] == payload["nnz"]
    assert ref["covered_per_eye"] == payload["covered_per_eye"]
    assert ref["covered_mask"] == payload["covered_mask"]
    np.testing.assert_allclose(payload["scene_columns"], ref["scene_columns"], rtol=0, atol=1e-9)
