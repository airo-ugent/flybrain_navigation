"""Closed-loop directional criterion, drop from nominal, reliability rule (docs/04 E3, 1.2)."""

import numpy as np
import pytest

from analysis import directional as dr


def test_criterion_at_k49():
    null = np.arange(49.0)  # 80th percentile = 38.4
    assert np.percentile(null, 80) == pytest.approx(38.4)
    assert dr.holds(38.5, null)
    assert not dr.holds(38.4, null)
    assert not dr.holds(20.0, null)


def test_drop_from_nominal():
    np.testing.assert_allclose(dr.drop_from_nominal([0.9, 0.8], [0.6, 0.8]), [0.3, 0.0])


def test_reliability_rule_uses_the_larger_of_null_sd_and_delta():
    assert dr.reliable(0.004, null_sd=0.02, delta=0.01)
    assert not dr.reliable(0.005, null_sd=0.02, delta=0.01)
    assert not dr.reliable(0.005, null_sd=0.001, delta=0.02)
    assert dr.reliable(0.0049, null_sd=0.001, delta=0.02)
