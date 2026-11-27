"""Fisheye model and the spike's field and marker measurements on synthetic renders."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim.spike.fisheye_measure import field_limit, marker_directions, match_markers
from sim.twin_import.camera_model import (
    BASE_FISHEYE,
    PLATFORM_FIELD_LIMIT_DEG,
    PLATFORM_IMAGE_CIRCLE_PX,
    SAMPLER_SIZE,
    vertical_half_field_deg,
)


def test_platform_image_circle_matches_field_limit():
    r = float(BASE_FISHEYE.radius_px(math.radians(PLATFORM_FIELD_LIMIT_DEG)))
    assert r == pytest.approx(PLATFORM_IMAGE_CIRCLE_PX, abs=0.5)


def test_sampler_scaling():
    low = BASE_FISHEYE.scaled(*SAMPLER_SIZE)
    assert low.fx == pytest.approx(57.5)  # docs/05 section 2.3
    assert (low.width, low.height) == SAMPLER_SIZE


def test_vertical_field_about_68deg():
    assert vertical_half_field_deg() == pytest.approx(68.0, abs=1.5)  # docs/05 section 2.6


def test_project_unproject_round_trip():
    rng = np.random.default_rng(1)
    r = rng.uniform(0, 1090, 300)  # inside the monotonic range (about 1096 px)
    a = rng.uniform(-np.pi, np.pi, 300)
    u, v = 960 + r * np.cos(a), 600 + r * np.sin(a)
    keep = (u >= 0) & (u <= 1919) & (v >= 0) & (v <= 1199)
    u, v = u[keep], v[keep]
    rays = BASE_FISHEYE.unproject(u, v)
    back = BASE_FISHEYE.project(rays)
    np.testing.assert_allclose(back[:, 0], u, atol=1e-6)
    np.testing.assert_allclose(back[:, 1], v, atol=1e-6)


def test_corners_beyond_lens_are_nan():
    assert np.isnan(BASE_FISHEYE.pixel_theta(0.0, 0.0))
    assert not np.isnan(BASE_FISHEYE.pixel_theta(0.0, 600.0))


def synthetic_render(model, limit_deg):
    vv, uu = np.mgrid[0 : model.height, 0 : model.width]
    return np.degrees(model.pixel_theta(uu, vv)) <= limit_deg


@pytest.mark.parametrize("limit", [90.1, 100.0])
def test_field_limit_full_resolution(limit):
    lim, rad, nb = field_limit(BASE_FISHEYE, synthetic_render(BASE_FISHEYE, limit))
    assert nb > 10
    assert lim == pytest.approx(limit, abs=0.15)
    assert rad == pytest.approx(float(BASE_FISHEYE.radius_px(math.radians(limit))), abs=1.0)


def test_field_limit_sampler_size():
    low = BASE_FISHEYE.scaled(*SAMPLER_SIZE)
    lim, _, nb = field_limit(low, synthetic_render(low, 90.1))
    assert nb > 5
    assert lim == pytest.approx(90.1, abs=1.0)


def test_markers_found_on_synthetic_render():
    model = BASE_FISHEYE
    markers = marker_directions(model)
    assert len(markers) > 20
    pred = model.project(np.array([d for _, d in markers]))
    mask = np.zeros((model.height, model.width), bool)
    vv, uu = np.mgrid[0 : model.height, 0 : model.width]
    for u, v in pred:
        mask |= (uu - u) ** 2 + (vv - v) ** 2 <= 3.0**2
    res = match_markers(mask, pred)
    assert res["found"] == len(markers)
    assert res["max_px"] < 0.3
