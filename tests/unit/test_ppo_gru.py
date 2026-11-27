"""PPO-GRU (baselines/ppo_gru): sizes, GAE, the recurrent replay, the normaliser, learning on a toy task."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import baselines.ppo_gru as ppo  # noqa: E402
from baselines.common import gru_params  # noqa: E402

P = {"gamma": 0.9, "lam": 0.95, "clip": 0.2, "epochs": 4, "minibatches": 2, "lr": 3e-3, "value_coef": 0.5,
     "entropy_coef": 0.0, "max_grad_norm": 1.0, "rollout_steps": 16, "action_scale": [1.0, 1.0]}  # fmt: skip


def test_sizes_match_the_budget():
    wide, lum = ppo.ActorCritic(8726, 9, "matched", 0), ppo.ActorCritic(64, 9, "matched", 0)
    assert wide.actor_params() == lum.actor_params() == gru_params(70, 11, True) == 2765  # 2,634 target
    assert wide.proj.shape == (8726, 64) and lum.proj.numel() == 0
    std = ppo.ActorCritic(1442, 9, "standard", 0)
    assert (
        std.actor_params() == gru_params(1448, std.units, True) and abs(std.actor_params() / 1e6 - 1) < 0.01
    )


def test_gae_matches_a_plain_loop():
    rng = np.random.default_rng(0)
    r, v, done, last = (
        rng.normal(size=(7, 3)),
        rng.normal(size=(7, 3)),
        rng.random((7, 3)) < 0.3,
        rng.normal(size=3),
    )
    adv, ret = ppo.gae(*(torch.as_tensor(a) for a in (r, v, last, done)), 0.9, 0.8)
    want = np.zeros((7, 3))
    for j in range(3):
        a = 0.0
        for t in reversed(range(7)):
            nv = last[j] if t == 6 else v[t + 1, j]
            a = r[t, j] + 0.9 * nv * (1 - done[t, j]) - v[t, j] + 0.9 * 0.8 * (1 - done[t, j]) * a
            want[t, j] = a
    np.testing.assert_allclose(adv.numpy(), want, rtol=1e-12)
    np.testing.assert_allclose(ret.numpy(), want + v, rtol=1e-12)


def test_evaluate_replays_the_rollout():
    ac = ppo.ActorCritic(5, 2, "matched", 1)
    n = ac.norm.mean.numel()
    ac.norm.update(torch.randn(50, n) * 3 + 1)
    x, first = torch.randn(6, 4, n), torch.rand(6, 4) < 0.3
    h0 = torch.randn(4, ac.units)
    a, lp, h = torch.randn(6, 4, 2), [], h0
    with torch.no_grad():
        for t in range(6):
            dist, h = ac.act(x[t], h, first[t])
            lp.append(dist.log_prob(a[t]).sum(-1))
        got = ac.evaluate(x, h0, first).log_prob(a).sum(-1)
    torch.testing.assert_close(got, torch.stack(lp))


def test_normaliser_matches_numpy():
    rng = np.random.default_rng(2)
    a, b = rng.normal(2.0, 3.0, (40, 3)), rng.normal(-1.0, 0.5, (25, 3))
    n = ppo.Normaliser(3)
    n.update(torch.as_tensor(a, dtype=torch.float32))
    n.update(torch.as_tensor(b, dtype=torch.float32))
    both = np.vstack([a, b])
    np.testing.assert_allclose(n.mean.numpy(), both.mean(0), rtol=1e-4)
    np.testing.assert_allclose(n.var.numpy(), both.var(0), rtol=1e-4)


class Toy:
    """Vectorised toy with rl_env's interface: the best residual is (cur_0, -cur_1); episodes of 8 steps."""

    def __init__(self, n: int = 16, seed: int = 0):
        self.n, self.rng, self.k = n, np.random.default_rng(seed), np.zeros(n, int)

    def _obs(self):
        self.cur = self.rng.normal(size=(self.n, 4)).astype(np.float32)
        x = np.c_[self.cur, np.zeros((self.n, 6), np.float32)]
        return {"x": x, "priv": self.cur[:, :2].copy()}

    def reset(self):
        return self._obs()

    def step(self, a):
        err = ((a - self.cur[:, :2] * [1, -1]) ** 2).sum(1)
        self.k += 1
        trunc = self.k >= 8
        self.k[trunc] = 0
        z = np.zeros(self.n, bool)
        obs = self._obs()
        info = {"d_progress": -err, "terms": {"err": -err}, "contact": z, "arrived": z}
        return {"obs": obs, "final": obs, "reward": -err, "terminated": z, "truncated": trunc, "info": info}


def test_ppo_learns_the_toy_residual():
    curve = ppo.train(
        Toy(), ppo.ActorCritic(4, 2, "matched", 0), P, 16 * 16 * 40, "cpu", report=lambda r: None
    )
    first, last = curve[0]["reward_per_step"], np.mean([r["reward_per_step"] for r in curve[-5:]])
    assert len(curve) == 40 and last > 0.5 * first and last > -0.6  # from about -2.5 (zero mean, noise)
    assert all(r["time_limits"] == 32 for r in curve)  # 16 envs x 16 steps / 8
