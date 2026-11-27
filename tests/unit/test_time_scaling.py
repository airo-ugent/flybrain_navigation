"""Time-scaling factor s: geometry, the docs/05 1.2 rule and the 1.3 latency ceiling."""

import numpy as np
import pytest

from flybrain.interfaces import time_scaling as ts


def test_abeam_object_matches_docs05_example():
    # 0.4 m/s past an object 1 m abeam: 0.4 rad/s, about 23 deg/s (docs/05 1.2)
    w = ts.angular_speed(np.array([[0.0, 1.0]]), np.array([[-0.4, 0.0]]))
    assert w[0] == pytest.approx(0.4)
    assert np.degrees(w[0]) == pytest.approx(22.9, abs=0.1)


def test_head_on_point_has_no_angular_speed():
    assert ts.angular_speed(np.array([[2.0, 0.0]]), np.array([[-1.0, 0.0]]))[0] == 0.0


def test_annulus_points_stay_in_the_annulus():
    p = ts.annulus_points(np.random.default_rng(0), 10_000, 0.5, 5.0)
    r = np.hypot(p[:, 0], p[:, 1])
    assert r.min() >= 0.5 and r.max() <= 5.0
    # uniform in area: the median radius is sqrt of the mean of the squared bounds
    assert np.median(r) == pytest.approx(np.sqrt((0.25 + 25) / 2), rel=0.02)


def test_required_s_scales_speed_up_and_loom_down():
    assert ts.required_s(7.0, 28.0, loom=False) == pytest.approx(4.0)
    assert ts.required_s(400.0, 40.0, loom=True) == pytest.approx(10.0)


def test_rule_picks_nearest_in_summed_log_distance():
    assert ts.rule_s({"a": 4.0, "b": 11.0, "c": 11.0}) == 10
    assert ts.rule_s({"a": 1.0, "b": 1.2, "c": 30.0}) == 1
    assert ts.rule_s({"a": 3.0}) == 3
    # equal cost ties to the lower s
    assert ts.rule_s({"a": 1.0, "b": 3.0}) == 1  # 1 and 3 cost ln 3 each


def test_rule_cost_is_zero_on_exact_match():
    assert ts.rule_cost(3, {"a": 3.0, "b": 3.0}) == pytest.approx(0.0)


def test_core_budget_and_registration():
    t_stop = ts.stopping_time_ms(0.4, 1.0)
    assert t_stop == pytest.approx(400.0)
    # (400 - 176 - 3 * 20) / 3
    assert ts.core_budget_ms(3, t_stop, 176.0, 20.0) == pytest.approx(54.667, abs=1e-3)
    assert ts.register(10, [1, 3]) == 3
    assert ts.register(3, [1, 3, 10]) == 3
    assert ts.register(1, []) is None
