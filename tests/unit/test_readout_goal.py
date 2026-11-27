"""Shared goal controller: goal features, linear law, cross-fitted g_hat, command (docs/05 5.2, 6.4)."""

import numpy as np
import pytest

from flybrain.readout import goal


def _carrot(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, n), rng.uniform(0.2, 4.0, n), np.repeat(np.arange(n // 50), 50)


def test_goal_features_cap_distance_at_2_5_m():
    f = goal.goal_features(np.array([0.0, np.pi / 2]), np.array([1.0, 7.0]))
    np.testing.assert_allclose(f, [[0.0, 1.0, 1.0], [1.0, 0.0, 2.5]], atol=1e-12)


def test_linear_law_recovers_a_planted_law():
    phi, d, _ = _carrot()
    f = goal.goal_features(phi, d)
    a = np.array([[0.1, 1.2], [0.3, 0.0], [0.05, -0.2]])
    c = np.array([0.02, -0.01])
    law = goal.fit_linear_law(f, f @ a + c, lam=0.0)
    np.testing.assert_allclose(law[0], a, atol=1e-10)
    np.testing.assert_allclose(goal.linear_law(law, f), f @ a + c, atol=1e-10)


def test_cross_fitted_g_hat_learns_a_nonlinear_goal_share():
    phi, d, blocks = _carrot()
    f = goal.goal_features(phi, d)
    rng = np.random.default_rng(1)
    signal = np.column_stack([np.sin(2 * phi) * 0.2, np.minimum(d, 2.5) ** 2 * 0.1])
    e = signal + 0.01 * rng.normal(size=signal.shape)
    oof, models = goal.fit_g_hat(f, e, blocks)
    assert len(models) == 5 and len(models[0]) == 2
    resid = e - oof
    assert np.all(1 - resid.var(0) / e.var(0) > 0.95)
    np.testing.assert_allclose(goal.g_hat(models, f), signal, atol=0.05)


def test_g_hat_is_out_of_fold():
    # pure-noise e: in-sample trees would fit it, out-of-fold predictions must not
    phi, d, blocks = _carrot(seed=2)
    e = np.random.default_rng(3).normal(size=(len(phi), 1))
    oof, _ = goal.fit_g_hat(goal.goal_features(phi, d), e, blocks)
    assert 1 - ((e - oof) ** 2).sum() / ((e - e.mean()) ** 2).sum() < 0.0


def test_e_perp_is_y_minus_u_goal():
    y, y_free, g = np.ones((3, 2)), np.full((3, 2), 0.25), np.full((3, 2), 0.5)
    np.testing.assert_allclose(goal.e_perp(y, y_free, g), 0.25)


def test_command_adds_the_dn_path_and_couples_v_y_under_hm_c():
    u_goal = np.array([[0.3, 0.1]])
    x = np.array([[1.0, -1.0, 2.0]])
    w = np.array([[0.1, 0.0], [0.0, 0.2], [0.05, 0.05]])
    b = np.array([0.01, -0.02])
    u = goal.command(u_goal, x, w, b, kappa_c=0.5)
    vx, om = 0.3 + 0.1 + 0.1 + 0.01, 0.1 - 0.2 + 0.1 - 0.02
    np.testing.assert_allclose(u, [[vx, 0.5 * om, om]])


def test_parameter_budget():
    assert goal.n_params(1300) == 2602
    assert goal.n_params(1300) == pytest.approx(2600, rel=0.01)
