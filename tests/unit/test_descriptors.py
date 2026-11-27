"""Descriptors on synthetic systems with known answers (flybrain.descriptors)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from flybrain.descriptors import capacity as cap
from flybrain.descriptors import graph, states
from flybrain.descriptors.drive import rank_inputs

RNG = np.random.default_rng(0)


def delay_line(u: np.ndarray, n: int, start: int) -> np.ndarray:
    """States x_i(t) = u(t - i), i < n, for t >= start: memory capacity exactly n."""
    return np.stack([u[start - i : len(u) - i] for i in range(n)], axis=1)


def test_basis_counts():
    assert cap.basis(1, 3) == [((3, 1),)]
    assert sorted(cap.basis(2, 1)) == [((0, 1), (1, 1)), ((1, 2),)]
    # degree 3, largest delay 2: (2,3); (0 or 1, 1)(2,2); (0 or 1, 2)(2,1); (0,1)(1,1)(2,1)
    assert len(cap.basis(3, 2)) == 6


def test_targets_unit_variance_and_orthogonal():
    u = RNG.uniform(-1, 1, 200_000)
    y = cap.targets(u, [((0, 1),), ((0, 2),), ((0, 1), (3, 2)), ((-1, 1),)], 5, len(u) - 1)
    assert np.allclose(y.var(0), 1.0, atol=0.02)
    c = np.corrcoef(y.T)
    assert np.abs(c[np.triu_indices(4, 1)]).max() < 0.01


def test_memory_capacity_of_a_delay_line():
    """Known linear system: a 6-tap delay line has capacity 1 at delays 0 to 5 and 0 beyond (MC = 6)."""
    u = RNG.uniform(-1, 1, 3000)
    start = 20
    x = delay_line(u, 6, start)[:-3]  # room for the future (null) targets
    terms = [((k, 1),) for k in range(-3, 12)]
    y = cap.targets(u, terms, start, len(u) - 3)
    q = cap.state_basis(x)
    c = cap.capacity_projection(q, y)
    assert np.allclose(c[3:9], 1.0)
    assert c[:3].max() < 0.01 and c[9:].max() < 0.01
    blocks = np.arange(len(x)) // 100
    ccv = cap.capacity_cv(x, y, blocks)
    assert ccv[3:9].min() > 0.99 and ccv[:3].max() < 0.01 and ccv[9:].max() < 0.01


def test_ipc_totals_the_rank_of_a_nonlinear_system():
    """States u(t), u(t-1)^2 - 1/3 and u(t)u(t-2): degree 1, 2 and 2 capacities of 1 each, total 3."""
    u = RNG.uniform(-1, 1, 20_000)
    start = 10
    t = np.arange(start, len(u))
    x = np.stack([u[t], u[t - 1] ** 2 - 1 / 3, u[t] * u[t - 2]], axis=1)
    out = cap.ipc(x, u, start, [10, 6, 4], p=1e-6, patience=3)
    assert out["rank"] == 3
    assert out["by_degree"][1] == pytest.approx(1.0, abs=1e-6)
    assert out["by_degree"][2] == pytest.approx(2.0, abs=1e-6)
    assert out["total"] == pytest.approx(3.0, abs=1e-6)


def test_threshold_matches_null_capacity():
    """A target independent of the states exceeds the threshold at about rate p."""
    x = RNG.standard_normal((2000, 50))
    q = cap.state_basis(x)
    c = cap.capacity_projection(q, RNG.standard_normal((2000, 4000)))
    assert np.mean(c) == pytest.approx(50 / 2000, rel=0.05)
    assert np.mean(c >= cap.threshold(2000, 50, 0.01)) == pytest.approx(0.01, abs=0.006)


def test_ranks_of_planted_matrices():
    """Kernel states of rank 5, generalisation states of rank 2 at the same scale, noise at 1e-4: (5, 2);
    states that vary 100 times less than the kernel ones have generalisation rank 0."""
    k = RNG.standard_normal((200, 5)) @ RNG.standard_normal((5, 80))
    g = RNG.standard_normal((200, 2)) @ RNG.standard_normal((2, 80))
    noise = 1e-4 * RNG.standard_normal(k.shape)
    assert states.ranks(k + noise, g + noise, 1e-2) == (5, 2)
    assert states.ranks(k, 1e-2 * RNG.standard_normal(k.shape), 0.1) == (5, 0)


def test_participation_ratio():
    assert states.participation_ratio(RNG.standard_normal((50_000, 10))) == pytest.approx(10, rel=0.02)
    rank1 = np.outer(RNG.standard_normal(500), RNG.standard_normal(30))
    assert states.participation_ratio(rank1) == pytest.approx(1.0)


def test_echo_state_settles_after_a_transient():
    a = RNG.standard_normal((100, 8)) * 5
    b = a.copy()
    b[:10] += 3.0  # differ for the first 10 samples
    out = states.echo_state(a, b, sample_ms=20.0, window_ms=1000.0)
    assert out["settle_ms"] == 200.0 and out["passes"]
    b[-1] += 3.0  # differ at the end: no convergence
    out = states.echo_state(a, b, sample_ms=20.0, window_ms=1000.0)
    assert out["settle_ms"] is None and not out["passes"]


def test_lyapunov_exponent_of_an_exponential():
    t = np.arange(100) * 0.02
    d = np.where(t >= 0.4, 1e-3 * np.exp(5.0 * (t - 0.4)), 0.0)
    assert states.lyapunov_exponent(d, 20.0, 500.0) == pytest.approx(5.0)
    assert np.isnan(states.lyapunov_exponent(np.zeros(10), 20.0, 500.0))


def test_path_length_profile_on_a_chain():
    """0 -> 1 -> 2 -> 3, 4 isolated: from {0}, targets 2, 3, 4 lie at 2, 3 and nowhere."""
    w = sp.csr_matrix((np.ones(3), ([0, 1, 2], [1, 2, 3])), shape=(5, 5))
    assert graph.hops_from(w, np.array([0])).tolist() == [0, 1, 2, 3, -1]
    out = graph.path_length_profile(w, np.array([0]), np.array([2, 3, 4]))
    assert out == {"counts": [0, 0, 1, 1], "unreachable": 1, "mean": 2.5}


def test_spectral_gap_of_known_graphs():
    """Normalised Laplacian: complete graph K_n has lambda_2 = n / (n - 1); the ring C_n 1 - cos(2 pi / n)."""
    n = 12
    k = sp.csr_matrix(np.ones((n, n)) - np.eye(n))
    assert graph.spectral_gap(k)["gap"] == pytest.approx(n / (n - 1))
    i = np.arange(40)
    ring = sp.csr_matrix((-np.ones(40), (i, (i + 1) % 40)), shape=(40, 40))  # signs ignored, one direction
    out = graph.spectral_gap(ring)
    assert out["gap"] == pytest.approx(1 - np.cos(2 * np.pi / 40)) and out["component"] == 40


def test_rank_inputs_share_the_washout_and_the_template():
    """Kernel trials differ after the wash-out; generalisation trials stay near one template."""
    u = rank_inputs(np.linspace(-1, 1, 5), trials=4, frames=6, noise=0.01, rng=np.random.default_rng(1))
    assert u.shape == (11, 8) and (u[:5] == np.linspace(-1, 1, 5)[:, None]).all()
    assert (states.singular_values(u[5:, :4].T) > 1e-3).sum() == 3  # 4 rows, centred
    assert np.abs(u[5:, 4:] - u[5:, 4:].mean(1, keepdims=True)).max() < 0.05
