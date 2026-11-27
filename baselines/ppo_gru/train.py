"""Train PPO-GRU in the batched twin, then evaluate it and u_goal alone (docs/06 2.1, docs/04 E7). A smoke.

Isaac Lab, headless, GPU 0. The environment is sim/tasks/rl_env.py over the config's batch rooms; PPO is
baselines/ppo_gru (plain torch). After training, two deterministic evaluations from every room's start
(``eval_steps`` steps): the policy's mean action, and the zero residual (u_goal alone, the floor controller);
each room's first episode is summarised, and the policy's environment 0 is recorded for the movie.

Run (licence accepted):
    scripts/polite_run.sh -c 6 -m 48G -g 0 -t ppo-smoke -- env OMNI_KIT_ACCEPT_EULA=YES timeout 7200 \
        ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python baselines/ppo_gru/train.py \
        experiments/E7_rl/ppo_smoke.yaml

Output data/derived/ppo_gru/<run>/: result.json (checks, metrics), run.yaml (config, sources with their
SHA-256, git state), curve.json, eval.json, policy.pt (state dict), rollout/ (cam_C01..C04.npz, streams.npz).
Log with ``uv run --frozen --extra frontend python -m baselines.ppo_gru.log <run dir>``.
Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sim.spike._common import GpuMonitor, Spike, preflight, run_guarded, start_app  # noqa: E402
from sim.tasks import controller as ctl  # noqa: E402

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

OUT = REPO / "data" / "derived" / "ppo_gru"
GPU_CAP_MIB = 8 * 1024  # this task's peak (shared card)
A2_ENV_STEPS_PER_S, A5_STEPS = 2000, 20_000_000  # docs/04 section 3.1
SMOKE = "PPO-GRU training smoke, not a result; stand-ins for the PI's open decisions"

parser = argparse.ArgumentParser(description="PPO-GRU in the twin")
parser.add_argument("config", type=Path)
parser.add_argument("--env_steps", type=int, default=None, help="override the config (preflight runs)")
parser.add_argument("--eval_steps", type=int, default=None, help="override the config (preflight runs)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True


class Run(Spike):
    """Writes to data/derived/ppo_gru/<run>/; samples this process's GPU memory (8 GB cap)."""

    def __post_init__(self) -> None:
        self.out_dir = OUT / self.run_id
        self.out_dir.mkdir(parents=True, exist_ok=False)
        self.monitor = GpuMonitor().start()
        self.own_peak_mib = 0

    def sample_own(self) -> None:
        q = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
        out = subprocess.run(q, capture_output=True, text=True).stdout
        mib = [int(m) for p, m in (r.split(",") for r in out.strip().splitlines()) if int(p) == os.getpid()]
        self.own_peak_mib = max(self.own_peak_mib, *mib, 0)

    def gpu_checks(self) -> None:
        super().gpu_checks()
        self.metric("own_gpu_peak_mib", self.own_peak_mib)
        self.check(
            "own_gpu_under_8GB",
            0 < self.own_peak_mib <= GPU_CAP_MIB,
            self.own_peak_mib,
            f"<= {GPU_CAP_MIB} MiB",
            note="nvidia-smi per-process samples",
        )


spike = Run("ppo_gru", {k: str(v) for k, v in vars(args).items()}, gpu=gpu)
app = start_app(spike, args)  # held until the hard exit
ctl.overlay()


def evaluate(env, ac, steps: int, scale) -> tuple[list, dict | None]:
    """Deterministic run from every start, the policy's mean action times ``scale`` (None: zero residual,
    u_goal alone, not recorded): each room's first episode summarised; the policy's env 0 recorded."""
    import numpy as np
    import torch

    n = env.n
    obs, h = env.reset(), torch.zeros(n, ac.units, device="cuda:0")
    first, live = torch.ones(n, dtype=torch.bool, device="cuda:0"), np.ones(n, bool)
    eps = [{"steps": 0, "return": 0.0, "min_clearance_m": np.inf, "protective_steps": 0} for _ in range(n)]
    rec = None if scale is None else {}
    for k in range(steps):
        with torch.no_grad():
            dist, h = ac.act(ac.inputs(torch.as_tensor(obs["x"], device="cuda:0")), h, first)
        res = np.zeros((n, 2)) if scale is None else dist.mean.cpu().numpy() * np.asarray(scale)
        u_goal = obs["u_goal"]
        out = env.step(res)
        i = out["info"]
        done = out["terminated"] | out["truncated"]
        for e in np.flatnonzero(live):
            ep = eps[e]
            ep["steps"] += 1
            ep["return"] += float(out["reward"][e])
            ep["min_clearance_m"] = min(ep["min_clearance_m"], float(i["clearance"][e].min()))
            ep["protective_steps"] += int(i["protective"][e])
            if done[e]:
                ep.update(
                    progress_m=float(i["progress"][e]),
                    route_m=float(env.length[e]),
                    contact=bool(i["contact"][e]),
                    arrived=bool(i["arrived"][e]),
                )
        if rec is not None and live[0]:
            row = {
                "t": i["t"][0],
                "pose": i["pose"][0],
                "carrot": i["carrot"][0],
                "u_goal": u_goal[0],
                "residual": res[0],
                "sat": i["sat"][0],
                "applied": i["applied"][0],
                "scan": i["scan"][0],
                "people": i["people"][0],
                "progress": i["progress"][0],
                "clearance": i["clearance"][0],
                "protective": i["protective"][0],
                "contact": i["contact"][0],
                "f_c": i["f_c"][0],
                **{f"r_{t}": v[0] for t, v in i["terms"].items()},
                **{f"cam_{c.cam_id}": i["rgb"][0, j].cpu().numpy() for j, c in enumerate(env.b.cams)},
            }
            for key, v in row.items():
                rec.setdefault(key, []).append(v)
        live &= ~done
        first, obs = torch.as_tensor(done, device="cuda:0"), out["obs"]
        if k % 250 == 0:
            spike.sample_own()
        if not live.any():
            break
    for e in np.flatnonzero(live):  # still running at the end of the evaluation
        eps[e].update(progress_m=float(env.s[e]), route_m=float(env.length[e]), contact=False, arrived=False)
    return eps, rec


def save_rollout(out: Path, env, rec: dict) -> None:
    import numpy as np

    from sim.tasks import safety

    out.mkdir()
    v = env.v[0]
    for c in env.b.cams:
        np.savez_compressed(out / f"cam_{c.cam_id}.npz", images=np.stack(rec.pop(f"cam_{c.cam_id}")))
    np.savez_compressed(
        out / "streams.npz",
        **{k: np.asarray(x) for k, x in rec.items()},
        route=env.routes[0],
        floor_rects=v.floor_rects(),
        n_people=len(v.people),
        clutter=np.array([[x, y, s[0], s[-1], k == "box"] for k, x, y, s, _, _ in v.clutter]).reshape(-1, 5),
        outline=safety.OUTLINE,
        field_protective=safety.FIELDS["protective"],
    )


def body(sp: Run) -> None:
    import numpy as np
    import torch
    import yaml

    import baselines.ppo_gru as ppo
    from flybrain.connectome.sources import sha256_file
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd
    from flybrain.interfaces import input_map as im
    from flybrain.provenance.run_card import git_state
    from flybrain.readout.goal import law_of
    from sim.tasks import rl_env
    from sim.tasks.commands import CONTROL_PERIOD_S

    cfg = ppo.load_config(args.config)
    p = dict(cfg.ppo)
    env_steps = args.env_steps or cfg.env_steps
    eval_steps = args.eval_steps or cfg.eval_steps
    batch = REPO / cfg.batch
    variants, seconds = rl_env.rooms(batch, cfg.num_envs)
    law, law_sha = law_of(REPO / cfg.bundle)
    m = im.load(
        REPO / cfg.input_map,
        expect_anatomy=cfg.input_map_anatomy,
        expect_calibration=cfg.input_map_calibration,
    )
    eyes = rl_env.Eyes(m, FlyvisFrontEnd.load(), cfg.num_envs, "cuda:0", cfg.sensor, cfg.size)
    t0 = time.time()
    env = rl_env.TwinEnv(
        variants, seconds, law, eyes, cfg.reward, round(cfg.cmd_delay_s / CONTROL_PERIOD_S), cfg.spp
    )
    sp.metric("scene_build_s", round(time.time() - t0, 2))
    ac = ppo.ActorCritic(eyes.n_sensor, rl_env.N_PRIV, cfg.size, cfg.seed).to("cuda:0")
    sp.metric("actor_params", ac.actor_params())
    sha, dirty = git_state()
    names = yaml.safe_load((batch / "batch.yaml").read_text())["episodes"][: cfg.num_envs]
    run = {
        "status": SMOKE,
        "config": cfg.model_dump(mode="json"),
        "env_steps": env_steps,
        "eval_steps": eval_steps,
        "sources": {
            "batch": cfg.batch,
            "batch_yaml_sha256": sha256_file(batch / "batch.yaml"),
            "room_manifests_sha256": {e: sha256_file(batch / e / "manifest.yaml") for e in names},
            "law_npz_sha256": law_sha,
            "input_map": m.hashes(),
            "twin_usd": env.b.usd_path,
            "textures": env.b.textures,
            "git_sha": sha,
            "git_dirty": dirty,
        },
        "observation": f"baselines.common.observation ({cfg.sensor} minus grey, f_c, measured twist), "
        "held one control period",
        "rsl_rl": "imports in the Isaac venv (5.4.1), not used: plain torch PPO",
    }
    (sp.out_dir / "run.yaml").write_text(
        yaml.safe_dump(json.loads(json.dumps(run, default=str)), sort_keys=False)
    )

    def report(row):
        sp.sample_own()
        print(
            f"[ppo] update {row['update']}: {row['env_steps']} steps, "
            f"reward/step {row['reward_per_step']:.4f}, "
            f"progress/step {row['progress_m_per_step']:.4f} m, contacts {row['contacts']}, "
            f"rollout {row['t_rollout_s']:.1f} s, update {row['t_update_s']:.2f} s",
            flush=True,
        )

    torch.cuda.synchronize()
    t0 = time.time()
    curve = ppo.train(env, ac, p, env_steps, "cuda:0", report)
    wall = time.time() - t0
    (sp.out_dir / "curve.json").write_text(json.dumps(curve, indent=1))
    torch.save(ac.state_dict(), sp.out_dir / "policy.pt")
    steps = curve[-1]["env_steps"]
    rate = steps / wall
    sp.metric("train_env_steps", steps)
    sp.metric("train_wall_s", round(wall, 1))
    sp.metric("env_steps_per_s", round(rate, 2))
    sp.metric("env_steps_per_s_over_A2", round(rate / A2_ENV_STEPS_PER_S, 5))
    sp.metric("A5_hours_per_seed_at_this_rate", round(A5_STEPS / rate / 3600, 1))
    sp.metric("env_stage_s", {k: round(v, 1) for k, v in env.sec.items()})
    sp.metric("policy_s", round(sum(r["t_policy_s"] for r in curve), 1))
    sp.metric("update_s", round(sum(r["t_update_s"] for r in curve), 1))
    sp.metric("torch_peak_allocated_gb", round(torch.cuda.max_memory_allocated() / 1e9, 3))
    sp.check("trained_to_env_steps", steps >= env_steps, steps, f">= {env_steps}")
    finite = all(np.isfinite(r["reward_per_step"]) and np.isfinite(r["value_loss"]) for r in curve)
    sp.check("curve_finite", finite, len(curve), "finite reward and losses")

    evals = {}
    for name, scale in (("policy", p["action_scale"]), ("goal", None)):
        eps, rec = evaluate(env, ac, eval_steps, scale)
        evals[name] = eps
        if rec:
            save_rollout(sp.out_dir / "rollout", env, rec)
        prog = [e["progress_m"] for e in eps]
        print(
            f"[ppo] eval {name}: progress median {np.median(prog):.2f} m, contacts "
            f"{sum(e['contact'] for e in eps)}, arrivals {sum(e['arrived'] for e in eps)}",
            flush=True,
        )
    (sp.out_dir / "eval.json").write_text(json.dumps(evals, indent=1, default=float))
    sp.metric(
        "eval_progress_median_m",
        {k: float(np.median([e["progress_m"] for e in v])) for k, v in evals.items()},
    )
    sp.metric("eval_contacts", {k: sum(e["contact"] for e in v) for k, v in evals.items()})
    sp.metric("eval_arrivals", {k: sum(e["arrived"] for e in v) for k, v in evals.items()})


run_guarded(spike, body)
