"""RO-lin ridge, nested scene-blocked CV and the information retained (docs/05 6.4; docs/04 1.3, 1.8)."""

import numpy as np
import pytest

from flybrain.readout import ridge


def _planted(noise, n_blocks=20, per_block=50, n=30, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(5.0, 3.0, (n_blocks * per_block, n))
    w = rng.normal(size=(n, 2))
    y = x @ w + 0.7 + noise * rng.normal(size=(len(x), 2))
    return x, y, np.repeat(np.arange(n_blocks), per_block)


def test_folds_follow_blocks_only():
    blocks = np.array([7, 7, 3, 3, 9, 1, 1])
    f = ridge.block_folds(blocks, 2)
    assert f.tolist() == [0, 0, 1, 1, 1, 0, 0]  # sorted ids 1, 3, 7, 9 -> folds 0, 1, 0, 1
    assert ridge.block_folds(blocks[::-1], 2).tolist() == f[::-1].tolist()


def test_r2_is_unclipped():
    y = np.array([0.0, 1.0, 2.0])
    assert ridge.r2(y, y)[0] == 1.0
    assert ridge.r2(y, -y)[0] < -1.0


def test_ridge_path_matches_closed_form_with_unpenalised_bias():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(40, 3)), rng.normal(size=(40, 2))
    ((w, b),) = ridge.ridge_path(x, y, [2.0])
    xc, yc = x - x.mean(0), y - y.mean(0)
    w_ref = np.linalg.solve(xc.T @ xc + 2.0 * np.eye(3), xc.T @ yc)
    np.testing.assert_allclose(w, w_ref, atol=1e-10)
    np.testing.assert_allclose(b, y.mean(0) - x.mean(0) @ w_ref, atol=1e-10)


def test_planted_linear_readout_gives_r2_near_one():
    x, y, blocks = _planted(noise=0.01)
    out = ridge.nested_cv(x, y, blocks)
    assert out["I"] > 0.999
    assert len(out["lam"]) == 5 and all(lam in ridge.LAMBDAS for lam in out["lam"])
    assert out["lam"][0] == pytest.approx(1e-4)  # nearly noiseless: the smallest lambda wins


def test_known_noise_gives_the_expected_r2():
    # y = x w + noise with Var(xw) = Var(noise): R² near 0.5 per output
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2000, 1))
    y = np.column_stack([x[:, 0], -x[:, 0]]) + rng.normal(size=(2000, 2))
    out = ridge.nested_cv(x, y, np.repeat(np.arange(40), 50))
    np.testing.assert_allclose(out["r2"], 0.5, atol=0.05)


def test_pure_noise_retains_nothing():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(1000, 20)), rng.normal(size=(1000, 2))
    i = ridge.information_retained(x, y, np.repeat(np.arange(20), 50))
    assert -0.05 < i < 0.01
    assert ridge.nested_cv(x, y, np.repeat(np.arange(20), 50))["lam"][0] >= 1e2


def test_fit_and_predict_standardise_with_training_statistics():
    x, y, _ = _planted(noise=0.0, n_blocks=2)
    m = ridge.fit(x, y, 1e-6)
    np.testing.assert_allclose(ridge.predict(m, x), y, atol=1e-4)
    assert np.all(m["sd"] >= 1.0)
