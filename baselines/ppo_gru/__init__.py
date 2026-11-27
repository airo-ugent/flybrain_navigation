"""PPO-GRU: a GRU actor and a privileged critic trained by PPO as a residual on u_goal (docs/06 2.1; E7).

Plain torch, no RL library (the Isaac venv's rsl-rl 5.4.1 imports but is not used). The actor reads the
observation row of sim/tasks/rl_env.py (baselines/common.observation: the sensor, f_c and the measured
twist, held one control period as the core's input), the sensor projected to 64 by a fixed seeded Gaussian
matrix at matched size when wider; its Gaussian action, times the config's action scale, is the residual
(v_x, omega) the environment adds to u_goal. The critic (training only, not counted in the budget) is an MLP
on the actor's inputs and the privileged state. Sizes by baselines/common.gru_size, the log-SD counted:
matched 70 inputs, 11 units, 2,765 actor parameters against 2(N_DN + 1) = 2,634; standard nearest to one
million. The running input normalisers are statistics, not trained. The hidden state restarts with each
episode; the update re-runs whole rollout sequences per environment (BPTT over the rollout). Smoke, not a
result.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from baselines.common import N_GOAL, gru_size, projection


class Normaliser(nn.Module):
    """Running mean and variance of the inputs (merged per batch), clipped at +/- 10 SD."""

    def __init__(self, n: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).double()
        n, m, v = len(x), x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        d = m - self.mean
        self.var.copy_((self.var * self.count + v * n + d**2 * self.count * n / tot) / tot)
        self.mean.copy_(self.mean + d * n / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-10, 10)


CRITIC_UNITS = 128  # per hidden layer of the critic MLP
LOG_STD_INIT = -0.7  # initial log-SD of both action components


class ActorCritic(nn.Module):
    """GRU actor (Gaussian, state-independent SD) and an MLP critic on inputs plus privileged state."""

    def __init__(self, n_sensor: int, n_priv: int, size: str, seed: int):
        super().__init__()
        n_obs, h, _ = gru_size(n_sensor, size, log_sd=True)
        wide = n_obs - N_GOAL < n_sensor
        proj = torch.as_tensor(projection(n_sensor, seed, "ppo_gru").T) if wide else torch.zeros(0)
        self.register_buffer("proj", proj, persistent=False)
        torch.manual_seed(seed)
        self.units = h
        self.norm, self.cnorm = Normaliser(n_obs), Normaliser(n_obs + n_priv)
        self.gru, self.mu = nn.GRUCell(n_obs, h), nn.Linear(h, 2)
        self.log_std = nn.Parameter(torch.full((2,), LOG_STD_INIT))
        c = CRITIC_UNITS
        self.critic = nn.Sequential(
            nn.Linear(n_obs + n_priv, c), nn.Tanh(), nn.Linear(c, c), nn.Tanh(), nn.Linear(c, 1)
        )

    def actor_params(self) -> int:
        """Trainable actor parameters (the budget of docs/05 6.4)."""
        return sum(p.numel() for p in (*self.gru.parameters(), *self.mu.parameters(), self.log_std))

    def inputs(self, obs: torch.Tensor) -> torch.Tensor:
        """Raw actor inputs from observation rows: the sensor, projected where wide, then f_c and twist."""
        if not self.proj.numel():
            return obs
        return torch.cat([obs[..., :-N_GOAL] @ self.proj, obs[..., -N_GOAL:]], -1)

    def _next(self, x: torch.Tensor, h: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
        """The next hidden state; it restarts from zero where ``first``."""
        return self.gru(self.norm(x), h * (~first)[:, None])

    def act(self, x: torch.Tensor, h: torch.Tensor, first: torch.Tensor):
        """One step: the action distribution and the next hidden state."""
        h = self._next(x, h, first)
        return torch.distributions.Normal(self.mu(h), self.log_std.exp()), h

    def evaluate(self, x: torch.Tensor, h0: torch.Tensor, first: torch.Tensor):
        """A whole rollout (T, N, ...) from hidden h0: the action distribution per step."""
        h, out = h0, []
        for t in range(len(x)):
            h = self._next(x[t], h, first[t])
            out.append(h)
        return torch.distributions.Normal(self.mu(torch.stack(out)), self.log_std.exp())

    def value(self, x: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        """The critic's value of actor inputs x with the privileged state."""
        return self.critic(self.cnorm(torch.cat([x, priv], -1))).squeeze(-1)


def gae(r, v, last_v, done, gamma: float, lam: float):
    """Advantages and returns (T, N); ``done`` ends the episode after step t (bootstrap values of truncated
    steps are already in r)."""
    adv, a = torch.zeros_like(r), torch.zeros_like(last_v)
    for t in reversed(range(len(r))):
        nv = last_v if t == len(r) - 1 else v[t + 1]
        keep = 1.0 - done[t].to(r.dtype)
        a = r[t] + gamma * nv * keep - v[t] + gamma * lam * keep * a
        adv[t] = a
    return adv, adv + v


def _inputs(ac: ActorCritic, obs: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Actor inputs and privileged state of an observation dict, on ``device``."""
    return ac.inputs(torch.as_tensor(obs["x"], device=device)), torch.as_tensor(obs["priv"], device=device)


def collect(env, ac: ActorCritic, state: dict, steps: int, p: dict, device) -> tuple[dict, dict]:
    """``steps`` vectorised steps under the current policy; the rollout tensors and per-step statistics.
    ``state`` carries obs, hidden and the episode-start flags between rollouts."""
    t_env = t_pol = 0.0
    keys = ("x", "priv", "first", "act", "logp", "v", "r", "done")
    ro = {k: [] for k in keys}
    stats = {"reward": [], "d_progress": [], "terms": [], "ended": []}
    h0 = state["h"].clone()
    for _ in range(steps):
        t0 = time.perf_counter()
        with torch.no_grad():
            x, priv = _inputs(ac, state["obs"], device)
            dist, state["h"] = ac.act(x, state["h"], state["first"])
            a = dist.sample()
            v = ac.value(x, priv)
        t1 = time.perf_counter()
        out = env.step(a.cpu().numpy() * np.asarray(p["action_scale"]))
        t2 = time.perf_counter()
        r = torch.as_tensor(out["reward"], device=device, dtype=torch.float32)
        trunc = torch.as_tensor(out["truncated"], device=device)
        done = trunc | torch.as_tensor(out["terminated"], device=device)
        if trunc.any():  # bootstrap the time limit from the last state's value
            with torch.no_grad():
                r = r + p["gamma"] * ac.value(*_inputs(ac, out["final"], device)) * trunc
        for k, val in zip(
            keys, (x, priv, state["first"], a, dist.log_prob(a).sum(-1), v, r, done), strict=True
        ):
            ro[k].append(val)
        state["first"], state["obs"] = done, out["obs"]
        i = out["info"]
        stats["reward"].append(out["reward"])
        stats["d_progress"].append(i["d_progress"])
        stats["terms"].append(i["terms"])
        stats["ended"].append((i["contact"].sum(), i["arrived"].sum(), out["truncated"].sum()))
        t_pol, t_env = t_pol + t1 - t0 + time.perf_counter() - t2, t_env + t2 - t1
    ro = {k: torch.stack(v) for k, v in ro.items()}
    with torch.no_grad():
        last_v = ac.value(*_inputs(ac, state["obs"], device))
    ro["adv"], ro["ret"] = gae(ro["r"], ro["v"], last_v, ro["done"], p["gamma"], p["lam"])
    ro["h0"] = h0
    stats["t_env"], stats["t_policy"] = t_env, t_pol
    return ro, stats


def update(ac: ActorCritic, opt, ro: dict, p: dict) -> dict:
    """PPO epochs over minibatches of environments (whole sequences); the normalisers take the rollout."""
    n = ro["x"].shape[1]
    adv = (ro["adv"] - ro["adv"].mean()) / (ro["adv"].std() + 1e-8)
    log = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
    g = torch.Generator().manual_seed(int(ro["x"].shape[0] * 1000 + n))
    for _ in range(p["epochs"]):
        for idx in torch.randperm(n, generator=g).chunk(p["minibatches"]):
            dist = ac.evaluate(ro["x"][:, idx], ro["h0"][idx], ro["first"][:, idx])
            logp = dist.log_prob(ro["act"][:, idx]).sum(-1)
            ratio = (logp - ro["logp"][:, idx]).exp()
            a = adv[:, idx]
            pl = -torch.min(ratio * a, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * a).mean()
            vl = ((ac.value(ro["x"][:, idx], ro["priv"][:, idx]) - ro["ret"][:, idx]) ** 2).mean()
            ent = dist.entropy().sum(-1).mean()
            loss = pl + p["value_coef"] * vl - p["entropy_coef"] * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), p["max_grad_norm"])
            opt.step()
            with torch.no_grad():
                log["approx_kl"].append(((ratio - 1) - ratio.log()).mean().item())
                log["clip_frac"].append(((ratio - 1).abs() > p["clip"]).float().mean().item())
            for k, val in (("policy_loss", pl), ("value_loss", vl), ("entropy", ent)):
                log[k].append(val.item())
    ac.norm.update(ro["x"])
    ac.cnorm.update(torch.cat([ro["x"], ro["priv"]], -1))
    return {k: float(np.mean(v)) for k, v in log.items()}


def train(env, ac: ActorCritic, p: dict, env_steps: int, device, report=print) -> list[dict]:
    """PPO until ``env_steps`` environment steps; the learning curve, one row per update."""
    opt = torch.optim.Adam(ac.parameters(), lr=p["lr"])
    n = env.n
    state = {
        "obs": env.reset(),
        "h": torch.zeros(n, ac.units, device=device),
        "first": torch.ones(n, dtype=torch.bool, device=device),
    }
    curve, done_steps = [], 0
    while done_steps < env_steps:
        t0 = time.perf_counter()
        ro, st = collect(env, ac, state, p["rollout_steps"], p, device)
        t1 = time.perf_counter()
        losses = update(ac, opt, ro, p)
        done_steps += p["rollout_steps"] * n
        terms = {k: float(np.mean([s[k] for s in st["terms"]])) for k in st["terms"][0]}
        ended = np.sum(st["ended"], axis=0)
        row = {
            "update": len(curve),
            "env_steps": done_steps,
            "reward_per_step": float(np.mean(st["reward"])),
            "progress_m_per_step": float(np.mean(st["d_progress"])),
            **{f"r_{k}": v for k, v in terms.items()},
            "contacts": int(ended[0]),
            "arrivals": int(ended[1]),
            "time_limits": int(ended[2]),
            **losses,
            "t_env_s": st["t_env"],
            "t_policy_s": st["t_policy"],
            "t_update_s": time.perf_counter() - t1,
            "t_rollout_s": t1 - t0,
        }
        curve.append(row)
        report(row)
    return curve


def load_config(path):
    """The validated training config (experiments/E7_rl/ppo_smoke.yaml)."""
    from flybrain.config import RunConfig

    class PpoConfig(RunConfig):
        batch: str
        num_envs: int
        bundle: str
        input_map: str
        input_map_anatomy: str
        input_map_calibration: str
        spp: int
        cmd_delay_s: float
        sensor: str
        size: str
        env_steps: int
        eval_steps: int
        reward: dict[str, float]
        ppo: dict[str, float | int | list[float]]

    return PpoConfig.from_yaml(path)
