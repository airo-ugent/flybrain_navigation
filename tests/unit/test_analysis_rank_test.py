"""Rank test, ties, minimum p, effect sizes and Holm (docs/04 section 1.2)."""

import numpy as np
import pytest

from analysis import rank_test as rt


def test_exact_p_on_99_draws():
    null = np.random.default_rng(0).normal(size=99)
    s0 = np.sort(null)[-5] + 1e-9  # four instances above
    assert rt.rank_p(s0, null) == pytest.approx(5 / 100)


@pytest.mark.parametrize(("k", "p_min"), [(99, 0.01), (49, 0.02), (39, 0.025), (20, 1 / 21)])
def test_minimum_p(k, p_min):
    assert rt.rank_p(10.0, np.zeros(k)) == pytest.approx(p_min)


def test_minimum_at_k20_rounds_to_0_048():
    assert round(rt.rank_p(1.0, np.zeros(20)), 3) == 0.048


def test_ties_count_against_the_connectome():
    null = np.r_[np.zeros(95), np.full(4, 1.0)]
    assert rt.rank_p(1.0, null) == pytest.approx(5 / 100)
    assert rt.rank_p(1.0, null, midrank=True) == pytest.approx(3 / 100)


def test_all_tied_gives_p_one_or_midrank_half():
    null = np.ones(99)
    assert rt.rank_p(1.0, null) == 1.0
    assert rt.rank_p(1.0, null, midrank=True) == pytest.approx(50.5 / 100)


def test_worst_gives_p_one_and_lower_tail_minimum():
    null = np.arange(1.0, 100.0)
    assert rt.rank_p(0.0, null) == 1.0
    assert rt.lower_p(0.0, null) == pytest.approx(0.01)
    assert rt.lower_p(1.0, null) == pytest.approx(0.02)  # a tie counts in the lower tail too


def test_effect_sizes():
    null = np.arange(1.0, 100.0)  # mean 50, median 50
    e = rt.effect(60.0, null)
    assert e["z"] == pytest.approx(10.0 / null.std(ddof=1))
    assert e["D"] == 10.0
    assert e["percentile"] == pytest.approx(59.5 / 99)


def test_holm_matches_hand_computation():
    np.testing.assert_allclose(rt.holm([0.01, 0.04]), [0.02, 0.04])
    np.testing.assert_allclose(rt.holm([0.04, 0.01]), [0.04, 0.02])
    np.testing.assert_allclose(rt.holm([0.03, 0.02, 0.9]), [0.06, 0.06, 0.9])
    assert rt.holm([0.6, 0.7]).max() == 1.0
