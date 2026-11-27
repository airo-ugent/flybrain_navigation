"""Deming nominal adjustment, the one rule of docs/04 E3 step 3."""

import numpy as np
import pytest

from analysis import nominal_adjust as na


def test_deming_with_ratio_one_is_orthogonal_regression():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 0.5 + 2.0 * x + rng.normal(size=200)
    a, b = na.deming(x, y, 1.0)
    pts = np.column_stack([x - x.mean(), y - y.mean()])
    v = np.linalg.svd(pts, full_matrices=False)[2][0]
    assert b == pytest.approx(v[1] / v[0])
    assert a == pytest.approx(y.mean() - b * x.mean())


def test_deming_recovers_the_slope_with_errors_in_both():
    rng = np.random.default_rng(1)
    t = rng.normal(size=20000)
    x = t + 0.5 * rng.normal(size=t.size)
    y = 1.0 + 0.7 * t + 0.25 * rng.normal(size=t.size)
    _, b = na.deming(x, y, ratio=0.25**2 / 0.5**2)
    assert b == pytest.approx(0.7, abs=0.02)
    assert np.polyfit(x, y, 1)[0] < 0.6  # ordinary least squares is attenuated


def test_deming_large_ratio_tends_to_ols():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=100), rng.normal(size=100)
    assert na.deming(x, y, 1e9)[1] == pytest.approx(np.polyfit(x, y, 1)[0], rel=1e-4)


def test_loo_residual_finds_the_point_off_the_line():
    x = np.linspace(0.0, 1.0, 21)
    y = 0.2 + 0.5 * x
    y[10] += 0.1
    res = na.loo_residuals(x, y, 1.0)
    assert res[10] == pytest.approx(0.1)
    np.testing.assert_allclose(np.delete(res, 10), 0.0, atol=0.02)
    assert na.loo_quadratic_residuals(x, y)[10] == pytest.approx(0.1, abs=0.01)


def test_error_ratio():
    assert na.error_ratio(var_deg=2.0, rel_deg=0.5, var_nom=1.0, rel_nom=0.8) == pytest.approx(5.0)


def test_band_is_the_rungs_5th_to_95th_percentile():
    null = np.arange(101.0)
    assert na.in_band(5.0, null) and na.in_band(95.0, null)
    assert not na.in_band(4.9, null) and not na.in_band(95.1, null)


def test_adjust_ranks_the_connectomes_residual():
    x = np.linspace(0.0, 1.0, 99)
    null_deg = 0.1 + 0.5 * x + 0.001 * np.sin(np.arange(99))
    out = na.adjust(0.5, 0.35 + 0.05, x, null_deg, ratio=1.0)  # 0.05 above the line
    assert out["in_band"] and out["p"] == pytest.approx(0.01)
    assert out["nominal_percentile"] == pytest.approx(0.5, abs=0.01)
    low = na.adjust(1.5, 0.9, x, null_deg, ratio=1.0)
    assert not low["in_band"] and low["p"] is None


def test_ego_corrected_mean_over_conditions():
    assert na.ego_corrected([0.5, 0.3], [0.1, 0.1]) == pytest.approx(0.3)
