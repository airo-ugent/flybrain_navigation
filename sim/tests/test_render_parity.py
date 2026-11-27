"""Render parity: scaled eye cameras, the in-image test, the measures of scripts/render_parity.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from flybrain.frontend.eye_sampler.camera import base_cameras
from sim.sensors.fisheye import INPUT_MAP, eye_cameras, read_map, sees

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def rp():
    spec = importlib.util.spec_from_file_location("render_parity_test", REPO / "scripts" / "render_parity.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


needs_map = pytest.mark.skipif(not (INPUT_MAP / "input_map.yaml").is_file(), reason="input map not built")


@needs_map
@pytest.mark.parametrize(("scale", "factor"), [(1, 8), (2, 4)])
def test_scaled_cameras_match_the_sampler_builder(scale, factor):
    for c, b in zip(eye_cameras(read_map(), scale), base_cameras(factor), strict=True):
        m = b.model
        assert (c.width, c.height, c.f, c.k) == (m.width, m.height, m.f, tuple(m.k))
        assert c.cx == pytest.approx(m.cx, abs=1e-12) and c.cy == pytest.approx(m.cy, abs=1e-12)


@needs_map
def test_sees_front_not_back():
    front = next(c for c in eye_cameras(read_map()) if c.cam_id == "C01")
    pts = np.array([[3.0, 0.0, 0.5], [-3.0, 0.0, 0.5], [3.0, 1.0, 0.5]])
    assert sees(front, pts).tolist() == [True, False, True]


def test_compare_identical_and_scaled(rp):
    rng = np.random.default_rng(0)
    ref = rng.normal(1.0, 0.2, (200, 30))
    same = rp.compare(ref.copy(), ref)
    assert same["rel_rms"] == 0.0 and same["corr_median"] == pytest.approx(1.0) and same["same"]
    off = rp.compare(ref * 1.1, ref)  # 10 % gain: correlation stays 1, relative RMS 0.1
    assert off["rel_rms"] == pytest.approx(0.1) and off["corr_median"] == pytest.approx(1.0)
    assert not off["same"]


def test_compare_drops_nan_features(rp):
    ref = np.random.default_rng(1).normal(size=(50, 4))
    ref[:, 2] = np.nan
    assert rp.compare(ref.copy(), ref)["same"]


def test_features_keep_covered_columns(rp):
    x = np.arange(3 * 2 * 5 * 721, dtype=float).reshape(3, 2, 5, 721)
    cov = np.zeros((2, 721), bool)
    cov[0, :3], cov[1, 10] = True, True
    assert rp.features(x, cov).shape == (3, 5 * 4)


def test_column_criterion_ignores_the_mean_luminance(rp):
    """Noise at 10 % of the temporal SD on a bright, little varying column: small against ||ref||, not
    against the SD; the column criterion uses the latter."""
    rng = np.random.default_rng(2)
    ref = 0.7 + 0.01 * rng.normal(size=(500, 20))
    x = ref + 0.001 * rng.normal(size=ref.shape)
    assert rp.compare(x, ref)["rel_rms"] < 0.01 and rp.compare(x, ref)["same"]  # r about 0.995
    out = rp.compare(x, ref, rp.COLUMN_RMS)
    assert out["rel_rms_over_sd"] == pytest.approx(0.1, rel=0.1) and not out["same"]
