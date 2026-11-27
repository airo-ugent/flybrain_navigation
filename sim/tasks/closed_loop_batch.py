"""The batched closed loop (docs/06 section 3.1 mode 2): N rooms of a twin batch in one InteractiveScene, in
lockstep through one controller. A smoke, not a result; stand-ins for the PI's open decisions throughout.

Isaac Lab, headless, GPU 0. Environment e is room ``--envs[e]`` of a T1 twin batch (sim/tasks/t1_batch.py:
redrawn with sim/scenes/t1.draw from its manifest's env_id, episode_seed and condition and checked against the
stored room, ``t1_rooms``) with its walkers, lights and textures; its route is the planner's path from the
room's start to the room's goal (sim/scenes/route.of_room); the scene is rl_env.build's with the T1 spawn and
spacing (no sonar caster: sonar is not recorded). The loop-room batches of the configs before PI decision 26
hold no T1 rooms and are refused; the Isaac path is not yet run on a T1 batch (none exists). Per 20 ms control
step, as sim/tasks/closed_loop.py: the eyes, scans and poses are read at t_k, every environment's carrot gives
f_c, and the controller (sim/tasks/controller.py with ``front.n = N``) takes the (N, 4, h, w, 3) images: W
samples them in one sparse product, adaptation runs per environment, flyvis steps all 2N eyes on its device,
the VPN operator gives N current vectors, the core runs at batch N on the GPU step (one instance, every row
from the same state and the same Poisson events), the DN filter and the readout give N commands. HM-c,
smoothing and the command delay per environment; four 5 ms physics steps move every base on the GPU. The
people yield to the robot under the teacher's rule (PI decision 44; ``crowds``: t1.crowd,
sim/scenes/people.Crowd unchanged) in sim/tasks/t1_batch.py's per-step order: each room's people are read at
the observation (their pose and their pose one period earlier, what the records and an arm's teacher view
read), the controller steps, then each crowd steps 20 ms against this step's observed base pose and is placed
for the next observation. An environment's episode ends at its first contact or at its arrival in the goal
region, that step included (PI decisions 6 and 18, 2026-10-12): the scorer's goal region
(flybrain.metrics.navigation.goal_time: within GOAL_M = 0.5 m of the room's goal, docs/04 section 1.8), not
the carrot's ``arrived`` (route.ARRIVAL_M, 0.3 m, still recorded; nothing here reads it). Its streams and
metrics stop there, so path is the path at that step; progress is the carrot's, not snapped (PI decision 21
withdrew decision 18's snap: pSPL's reference and progress are the scorer's, scripts/score_closed_loop.py
--end-rule goal). The batch stays in lockstep: after a contact the environment keeps stepping, after its
arrival its base holds still (zero command, zero twist, the pose held); nothing reads either. The loop stops
when every environment has ended, else after ``seconds``.

The arm ``goal`` is u_goal alone (controller.GOAL: the connectome's core runs, the readout is zero); it is
selectable like any arm. A bundle arm of kind N6 (controller.N6) runs with no core (controller.NoCore: the
filtered, projected currents in the core's place; its streams' dn_hz hold that state, not rates); one of
kind IL-GRU (controller.IL_GRU) runs the bundle's policy in it (controller.Gru: dn_hz holds its residual,
and the streams add ``obs``, the observation rows it read one step later). One of kind
controller.NAV2_STANDIN is the declared stand-in for Nav2, not Nav2 (PI decision 43, option B;
controller.Standin): built here from each room's scene facts (``scene_streams``: floor plan and scanner
origins) and episode seed, it reads this step's scan, pose, twist and carrot and no people state (people are
scan occupancy only); dn_hz holds its command. The run config may set ``step`` (the core's GPU step, else
the bundle config's) and ``poisson_seed`` (the core's kick seed, else the bundle config's ``seed``, as
before the field existed); both, resolved, go into run.yaml (config ``core``), its MLflow run card and
every manifest. It may set ``dagger_round`` k: the core and N6 arms then read DAgger round k's readouts
(sim/tasks/dagger.py, controller.Bundle); every manifest records it (0: the bundle's own). It may declare
``seen``, the seen conditions by name (default none; the documented family T4.S, docs/04 1.7), which every
manifest records and sim/tasks/dagger.seen reads.

Output data/derived/closed_loop_batch/<run>/: result.json, run.yaml (config, rooms, sources, throughput) and
per environment e<ii>-<arm>-<condition>/ (ii the room's index in the batch): cam_C01..C04.npz, streams.npz
(closed_loop.py's streams without sonar, with what the teacher reads, so any episode can be labelled offline
by flybrain/teacher/labels.label: the scene facts, ``scene_streams``, and per step ``teacher_view``'s
twist_obs, people_pose and people_vel; a DAgger round, sim/tasks/dagger.py), manifest.yaml (sources, git
state, parameters, the room, metrics, file SHA-256; camera frames only for the first ``cams`` environments
when the config sets it). ``log`` (project env) logs runs to MLflow (E3-closedloop): figure, rooms, the
4-environment tile movie, and per environment the rate-level match against one-environment runs of the same
rooms.

    scripts/polite_run.sh -c 6 -m 48G -g 0 -- env OMNI_KIT_ACCEPT_EULA=YES timeout 1500 \\
        ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python sim/tasks/closed_loop_batch.py --envs 0 1 2 3 \\
        [--config experiments/E3_closedloop/directional_k5.yaml --arm A --condition C --bundle B]
    uv run --frozen --extra frontend python -m sim.tasks.closed_loop_batch log <run> [<run> ...] \\
        --single <one-environment run> [...]

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from flybrain.metrics import navigation as nav  # noqa: E402
from sim.tasks import controller as ctl  # noqa: E402
from sim.tasks.controller import cuda  # noqa: E402

CONFIG = REPO / "experiments" / "E3_closedloop" / "batch.yaml"
OUT = REPO / "data" / "derived" / "closed_loop_batch"
GPU_CAP_MIB = 12 * 1024  # this task's peak on the shared card (orchestrator ruling 2026-10-12 17:50: the
# deterministic step at 16 rooms needs 10.3 GB)
SMOKE = (
    "batched closed-loop smoke, not a result: every number a smoke until the registration note is filed; "
    "PI decisions of 2026-10-12 taken, not registered; stand-ins for the open ones"
)
MATCH = {"corr_min": 0.99, "mean_diff_max_hz": 0.5}  # [design] rate-level match of an environment
STAND_IN = (
    "a declared stand-in for Nav2, not Nav2 (PI decision 43): the frozen teacher's MPPI chain on "
    "the lidar scan, the floor plan and the floor-plan carrot; people as scan occupancy only"
)


# -- pure (project env; sim/tests/test_closed_loop_batch.py) -------------------------------------------------


def throughput(sec: dict, n_env: int, n_ctrl: int) -> dict:
    """The batch loop against ledger A1 + A2 (0.125 GPU-s per robot second, i.e. 8 robot seconds or 400
    environment control steps per GPU-second); wall seconds on a shared card."""
    robot_s = n_env * n_ctrl * ctl.FRAME_S
    return {
        "environments": n_env, "control_steps": n_ctrl,
        "stage_s_per_step": {k: sec[k] / n_ctrl for k in ctl.STAGES},
        "loop_s_per_step": sec["wall"] / n_ctrl,
        "env_steps_per_s": n_env * n_ctrl / sec["wall"],
        "robot_s_per_wall_s": robot_s / sec["wall"],
        "wall_s_per_robot_s": sec["wall"] / robot_s,
        "over_A1_plus_A2": sec["wall"] / robot_s / ctl.A1_A2_GPU_S,
    }  # fmt: skip


def rate_match(a: dict, b: dict) -> dict:
    """Two episodes of one room (streams): the DN pool at rate level over their common steps (per-neuron mean
    rates: correlation, mean and largest difference; the per-step pool mean's largest difference) and the
    robot (largest position gap, final progress, largest saturated-command gap)."""
    n = min(len(a["t"]), len(b["t"]))
    ra, rb = a["dn_hz"][:n].mean(0), b["dn_hz"][:n].mean(0)
    gap = np.hypot(*(a["odom_pose"][:n, :2] - b["odom_pose"][:n, :2]).T)
    out = {
        "steps": n,
        "rate_corr": float(np.corrcoef(ra, rb)[0, 1]),
        "rate_mean_diff_hz": float((ra - rb).mean()),
        "rate_max_abs_diff_hz": float(np.abs(ra - rb).max()),
        "pool_mean_max_abs_diff_hz": float(np.abs(a["dn_hz"][:n].mean(1) - b["dn_hz"][:n].mean(1)).max()),
        "pool_mean_hz": [float(a["dn_hz"][:n].mean()), float(b["dn_hz"][:n].mean())],
        "path_max_gap_m": float(gap.max()),
        "progress_m": [float(a["progress"][n - 1]), float(b["progress"][n - 1])],
        "cmd_sat_max_abs_diff": float(np.abs(a["cmd_sat"][:n] - b["cmd_sat"][:n]).max()),
    }
    out["match"] = bool(out["rate_corr"] >= MATCH["corr_min"]
                        and abs(out["rate_mean_diff_hz"]) <= MATCH["mean_diff_max_hz"])  # fmt: skip
    return out


def in_goal(xy, goal) -> bool:
    """One step in the goal region: nav.goal_time's test (within nav.GOAL_M of the room's goal, docs/04
    section 1.8), the scorer's and the runner's one definition (PI decision 18)."""
    xy = np.asarray(xy, dtype=float)[None, :2]
    return nav.goal_time(np.zeros(1), xy, np.zeros(1), None, goal) is not None


def goal_step(z: dict) -> int | None:
    """The first step of streams (T, ...) in the goal region, or None: within nav.GOAL_M of the room's goal
    ``z["goal"]``; streams without one (the scripted-drive runs) read ``z["route"]``'s end past half the
    route (nav.goal_time)."""
    g = nav.goal_time(z["t"], z["odom_pose"][:, :2], z["progress"], z.get("route"), z.get("goal"))
    return None if g is None else int(np.searchsorted(z["t"], g))


def _end(z: dict) -> tuple[int, str, int | None]:
    """end_of's (steps kept, why) and the goal step (goal_step), from one goal_step call."""
    hit = np.flatnonzero(z["contact"])
    c, g = (int(hit[0]) if len(hit) else None), goal_step(z)
    if c is not None and (g is None or c <= g):
        return c + 1, "contact", g
    if g is not None:
        return g + 1, nav.ARRIVAL, g
    return len(z["t"]), "time", g


def end_of(z: dict) -> tuple[int, str]:
    """(steps kept, why the episode ended) of streams (T, ...): the first contact or goal-region arrival
    (goal_step), that step included ("contact" when both fall on it), else every step ("time")."""
    return _end(z)[:2]


def cut(z: dict) -> dict:
    """Streams (T, ...) ended at the first contact or arrival (inclusive), the route and the goal (not per
    step) left whole (cutting the route would shorten route_m and inflate pSPL); no snap (PI decision 21
    withdrew decision 18's). Idempotent: a cut episode cuts to itself."""
    n, why = end_of(z)
    return z if why == "time" else {k: v if k in ("route", "goal") else v[:n] for k, v in z.items()}


def ending(z: dict) -> dict:
    """How an episode ended, for its manifest: the reason, the last step and the arrival step (or None)."""
    n, why, g = _end(z)
    return {"ended_by": why, "end_step": n - 1, "end_t": float(z["t"][n - 1]), "arrival_step": g}


def t1_rooms(batch: Path, envs) -> list:
    """Rooms ``envs`` of a T1 twin batch, each redrawn from its manifest's env_id, episode_seed and condition
    (sim/scenes/t1.draw) and checked against the stored room."""
    from sim.scenes import t1

    names = yaml.safe_load((batch / "batch.yaml").read_text())["episodes"]
    out = []
    for i in envs:
        if not 0 <= i < len(names):
            raise ValueError(f"{batch.name} holds {len(names)} rooms, room {i} asked")
        e = yaml.safe_load((batch / names[i] / "manifest.yaml").read_text())["environment"]
        if "episode_seed" not in e:
            raise ValueError(f"{names[i]}: not a T1 room (no episode_seed; a loop-room batch)")
        v = t1.draw(e["env_id"], e["episode_seed"], e["condition"])
        if plain(v.record()) != plain(e["variant"]):
            raise ValueError(f"{names[i]}: the room drawn from its seed differs from its manifest")
        out.append(v)
    return out


def crowds(rooms) -> list:
    """Each T1 room's people under the teacher's yield rule (PI decision 44): t1.crowd
    (sim/scenes/people.Crowd, unchanged), stepped one control period at a time, as sim/tasks/t1_batch.py
    builds them."""
    from sim.scenes import t1
    from sim.tasks.commands import CONTROL_PERIOD_S

    return [t1.crowd(v, CONTROL_PERIOD_S) for v in rooms]


def teacher_view(now: np.ndarray, before: np.ndarray, twist_obs: np.ndarray) -> dict:
    """One step's streams that labels.label reads as the driving teacher would have read them (as
    sim/tasks/t1_batch.py records them): people_pose (N, 3) float64, people_vel (N, 2) the backward difference
    against the poses one control period earlier (flybrain/teacher/drive.people_states; a crowd's pose and
    prev), and twist_obs the measured twist at the observation (twist_fk is the twist after the step)."""
    from flybrain.teacher.drive import people_states

    vel = people_states(now[:, :2], before[:, :2])[:, 2:]
    return {
        "people_pose": np.asarray(now, float),
        "people_vel": vel,
        "twist_obs": np.asarray(twist_obs, float),
    }


def scene_streams(v) -> dict:
    """A T1 room's per-episode scene facts beside its streams: the floor plan and the scanner origins the
    teacher reads (flybrain/teacher/labels.scene, as sim/tasks/t1_batch.py writes them), the clutter, the
    people's names, the room's size, the L0 fields and the lidar azimuths."""
    from sim.sensors import range as rng
    from sim.tasks import safety

    bounds = np.array([-1, -1, 1, 1]) * (np.tile(v.size, 2) / 2 + 0.5)  # t1_batch.floor_bounds (Isaac)
    clutter = [[x, y, s[0], s[-1], k == "box"] for k, x, y, s, _, _ in v.clutter]
    return {
        "people_names": np.array([p.name for p in v.people], dtype=str), "floor_rects": v.floor_rects(),
        "floor_bounds": bounds, "lidar_origin": np.array([xyz[:2] for xyz, _ in rng.LIDARS.values()]),
        "clutter": np.array(clutter).reshape(-1, 5), "room_bounds": np.array(v.size),
        "field_protective": safety.FIELDS["protective"], "field_warning": safety.FIELDS["warning"],
        "outline": safety.OUTLINE, "lidar_azimuth": rng.lidar_azimuth(),
    }  # fmt: skip


def core_settings(cfg, run: dict):
    """(the bundle config with the run's GPU step, the core's settings): ``step`` and ``poisson_seed`` of the
    run config override the bundle config's step and seed (None or absent: unchanged)."""
    if run.get("step"):
        cfg = cfg.model_copy(update={"step": run["step"]})
    seed = cfg.seed if run.get("poisson_seed") is None else int(run["poisson_seed"])
    return cfg, {"step": cfg.step, "engine_seed": cfg.seed, "poisson_seed": seed}


# -- the run (Isaac Lab) -------------------------------------------------------------------------------------


def run() -> None:
    from sim.spike._common import GpuMonitor, Spike, preflight, run_guarded, start_app

    gpu = preflight()
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description="the batched closed loop (docs/06 3.1 mode 2)")
    ap.add_argument("--envs", nargs="+", type=int, required=True, help="room indices of the twin batch")
    ap.add_argument("--seconds", type=float, default=None, help="episode length (default: the config's)")
    ap.add_argument("--config", default=str(CONFIG), help="run config (default batch.yaml)")
    for k in ("arm", "condition", "bundle"):
        ap.add_argument(f"--{k}", default=None, help=f"the run's {k} (default: the config's)")
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    args.enable_cameras = True

    class Run(Spike):
        def __post_init__(self) -> None:
            self.out_dir = OUT / self.run_id
            self.out_dir.mkdir(parents=True, exist_ok=False)
            self.monitor = GpuMonitor().start()
            self.own_peak_mib = 0

        def sample_own(self) -> None:
            """This process's GPU memory (nvidia-smi per-process), its peak kept."""
            self.own_peak_mib = max(self.own_peak_mib, ctl.own_gpu_mib())

        def gpu_checks(self) -> None:
            super().gpu_checks()
            own = self.own_peak_mib
            self.metric("own_gpu_peak_mib", own)
            self.check("own_gpu_under_12GB", 0 < own <= GPU_CAP_MIB, own, f"<= {GPU_CAP_MIB} MiB",
                       note="this process, nvidia-smi per-process samples every 50 steps; 12 GB per the "
                       "orchestrator ruling of 2026-10-12 17:50 (pi-decisions-2026-10-12.md)")  # fmt: skip

    spike = Run("closed_loop_batch", vars(args), gpu=gpu)
    start_app(spike, args)
    ctl.overlay()
    run_guarded(spike, lambda sp: body(sp, args))


def body(sp, args) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd
    from flybrain.interfaces import input_map as im
    from sim.scenes import route, t1
    from sim.sensors.fisheye import SAMPLES_PER_PIXEL
    from sim.tasks import rl_env
    from sim.tasks.commands import CONTROL_PERIOD_S

    envs = args.envs
    run = yaml.safe_load(Path(args.config).read_text())
    run |= {k: v for k in ("seconds", "arm", "condition", "bundle") if (v := getattr(args, k)) is not None}
    if not all(run.get(k) for k in ("arm", "condition", "bundle")):
        raise SystemExit("arm, condition and bundle must be set (config or flags)")
    cfg, core = core_settings(ctl.load_config(REPO / run["closed_loop"]), run)
    run["core"] = core
    rooms = t1_rooms(REPO / run["twin_batch"], envs)
    routes = [route.of_room(v) for v in rooms]
    b = rl_env.build(rooms, SAMPLES_PER_PIXEL, t1)
    sp.sample_own()
    t0 = time.time()
    m = im.load(REPO / cfg.input_map, expect_anatomy=cfg.input_map_anatomy,
                expect_calibration=cfg.input_map_calibration)  # fmt: skip
    fe = FlyvisFrontEnd.load(run["flyvis_device"])
    front = ctl.FrontEnd(m, fe, cfg.conditions[run["condition"]], "cuda:0", len(rooms))
    bundle = ctl.Bundle(REPO / run["bundle"], cfg, front, run.get("dagger_round", 0))
    n_ctrl = round(run["seconds"] / CONTROL_PERIOD_S)
    # what a stand-in arm reads: the floor plan and the scanner origins (no clutter, no people)
    keep = ("floor_rects", "floor_bounds", "lidar_origin")
    scenes = [{k: scene_streams(v)[k] for k in keep} | {"seed": v.seed} for v in rooms]
    c = ctl.Controller(bundle, front, run["arm"], n_ctrl, core["poisson_seed"], scenes)
    sp.metric("controller_load_s", round(time.time() - t0, 2))
    arr, images, sec = episodes(sp, b, rooms, routes, c, cfg.cmd_delay_s, n_ctrl)
    tp = throughput(sec, len(rooms), sec["steps"])
    for k, v in tp.items():
        sp.metric(k, v)
    sp.metric("torch_peak_allocated_gb", round(torch.cuda.max_memory_allocated() / 1e9, 3))
    cams = run.get("cams", len(rooms))  # camera frames saved for the first ``cams`` environments
    jobs = [(e, v, arr[i], {k: x[i] for k, x in images.items()} if i < cams else {},
             share(sec, len(rooms), len(arr[i]["t"])))
            for i, (e, v) in enumerate(zip(envs, rooms, strict=True))]  # fmt: skip
    with ThreadPoolExecutor(6) as pool:
        res = dict(pool.map(lambda j: save(sp, b, bundle, run, *j), jobs))
    sp.metric("episodes", res)
    full = {k: r["control_steps"] == n_ctrl or r["ended_by"] != "time" for k, r in res.items()}
    sp.check("every_episode_ran", all(full.values()), full, "full length, or ended by a contact or arrival")
    sp.metric("pose_err_xy_yaw", sec["pose_err_xy_yaw"])
    # 1e-4: 7x the residual of steering without a joint wrap, 25x float32 at 64 m (wp3-pose-check-bound.md)
    sp.check("base_pose_follows_writes", sec["pose_err"] <= 1e-4, sec["pose_err"], "<= 1e-4 m or rad")
    doc = {"run": sp.run_id, "status": SMOKE, "config": run, "envs": envs,
           "rooms": [v.record() for v in rooms], "throughput": tp, "episodes": sorted(res)}  # fmt: skip
    (sp.out_dir / "run.yaml").write_text(yaml.safe_dump(plain(doc), sort_keys=False), encoding="utf-8")


def share(sec: dict, n_env: int, steps: int) -> dict:
    """One environment's share of the batch's stage and wall seconds over its own ``steps`` (1 / n_env of
    each batch step it ran; the steps after its end are excluded), with the batch's pose residual."""
    f = steps / (n_env * sec["steps"])
    return {k: sec[k] * f for k in (*ctl.STAGES, "wall")} | {"pose_err": sec["pose_err"]}


def episodes(sp, b, rooms, routes, c, delay_s: float, n_ctrl: int):
    """All environments in lockstep from their starts; per environment its streams (cut at contact or
    arrival) and images (N, T, h, w, 3) per camera; the batch's stage seconds. From its arrival step on an
    environment's base holds still (zero command and twist, the pose held) until the batch ends."""
    import math

    import torch

    from flybrain.readout import hmc
    from sim.scenes import people as pp
    from sim.scenes import route
    from sim.sensors import range as rng
    from sim.tasks import gpu_base as gb
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S, CommandDelay
    from sim.tasks.rl_env import tensor

    n, n_sub = len(rooms), round(CONTROL_PERIOD_S / PHYSICS_DT_S)
    azimuth = rng.lidar_azimuth()
    static = [safety.obstacles(v.walls, v.clutter) for v in rooms]
    carrots, delay = [route.Carrot(r) for r in routes], CommandDelay(delay_s)
    goals = [np.asarray(v.goal, dtype=float)[:2] for v in rooms]
    pose = cuda([v.start for v in rooms], torch.float64)
    twist = torch.zeros_like(pose)
    zero4, rb = torch.zeros(n, 4, device="cuda:0"), b.robot
    rb.write_joint_position_to_sim_index(position=zero4, joint_ids=b.steer_ids)
    rb.write_joint_velocity_to_sim_index(velocity=zero4, joint_ids=b.drive_ids)
    targets = rb.actuators.target_command
    targets.set_position_index(value=zero4, joint_ids=b.steer_ids)
    targets.set_velocity_index(value=zero4, joint_ids=b.drive_ids)

    def place(pose, twist):
        rb.write_root_pose_to_sim_index(root_pose=gb.root_pose(pose, b.origins).float())
        rb.write_root_velocity_to_sim_index(root_velocity=gb.root_velocity(pose, twist).float())

    crowd = crowds(rooms)

    def people() -> None:
        """Each environment's people where its crowd stands, written (unused slots below the floor)."""
        pos = np.zeros((len(b.peds), n, 7))
        pos[..., 2], pos[..., 6] = -20.0, 1.0
        for e, cw in enumerate(crowd):
            for i, (x, y, h) in enumerate(cw.pose):
                pos[i, e] = (x, y, pp.PED_Z, 0.0, 0.0, math.sin(h / 2), math.cos(h / 2))
        pos[..., :3] += b.origins_np[None]
        for ped, rows in zip(b.peds, pos, strict=True):
            ped.write_root_pose_to_sim_index(root_pose=cuda(rows))

    def physics(render: bool) -> None:
        b.scene.write_data_to_sim()
        b.sim.step(render=render)
        b.scene.update(PHYSICS_DT_S)

    def joints():
        d = rb.data
        return tensor(d.joint_pos)[:, b.steer_ids].double(), tensor(d.joint_vel)[:, b.drive_ids].double()

    place(pose, twist)
    people()
    physics(render=True)  # the sensors see the episode's first poses
    cmd, held = np.zeros((n, 3)), None
    rec = [{} for _ in range(n)]
    h, w = b.cams[0].height, b.cams[0].width
    images = {cam.cam_id: np.zeros((n, n_ctrl, h, w, 3), np.uint8) for cam in b.cams}
    sec = dict.fromkeys(ctl.STAGES, 0.0)
    pose_err, pose_ax, contact, still = 0.0, np.zeros(3), np.zeros(n, bool), np.zeros(n, bool)
    torch.cuda.synchronize()
    t_loop = time.perf_counter()
    for k in range(n_ctrl):
        t = k * CONTROL_PERIOD_S
        t0 = time.perf_counter()
        rgb = torch.stack([tensor(b.scene[cam.cam_id].data.output["rgb"])[..., :3] for cam in b.cams], 1)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        scan = rng.ranges(b.scene["lidar"]).reshape(n, len(rng.LIDARS), rng.N_LIDAR).astype(np.float32)
        rp = tensor(rb.data.root_pose_w).double()
        odom = np.c_[(rp[:, :2] - b.origins[:, :2]).cpu().numpy(), gb.yaw(rp[:, 3:7]).cpu().numpy()]
        d = odom - gb.integrate(pose, twist, PHYSICS_DT_S).cpu().numpy()  # physics moved pose by twist
        d[:, 2] = np.remainder(d[:, 2] + math.pi, 2 * math.pi) - math.pi
        pose_err = max(pose_err, float(np.abs(d).max()))  # the check's value
        pose_ax = np.maximum(pose_ax, np.abs(d).max(0))  # per axis (x, y, yaw), the metric pose_err_xy_yaw
        goal = [carrots[e].step(odom[e]) for e in range(n)]  # (xy, phi, d, progress, carrot's arrived)
        still |= [in_goal(odom[e], goals[e]) for e in range(n)]  # ended: the base stops
        f_c = np.array([route.goal_features(g[1], g[2]) for g in goal])
        tw_obs = twist.cpu().numpy()  # the measured twist at the observation (the teacher's, labels.label's)
        views = [teacher_view(cw.pose, cw.prev, tw) for cw, tw in zip(crowd, tw_obs, strict=True)]
        lidar = {"pose": odom, "carrot": np.array([g[0] for g in goal]), "scan": scan, "azimuth": azimuth}
        out = c.step(rgb, f_c, tw_obs, lidar)
        t3 = time.perf_counter()
        for cw, p in zip(crowd, odom, strict=True):  # the people's next poses, against this step's base pose
            cw.step(p)
        cmd = hmc.smooth(cmd, hmc.hm_c(out["cmd"]), CONTROL_PERIOD_S)
        cmd[still] = 0.0
        delay.send(t, cmd)
        hold = torch.as_tensor(still, device="cuda:0")[:, None]
        steer, wheel = joints()
        for i in range(n_sub):
            now = delay.arrived(t + i * PHYSICS_DT_S)
            now_s, now_w = joints()
            if now is not None and now is not held:
                held = now
                steer_t, wheel_t = b.base.inverse(cuda(held, torch.float64), now_s)
                targets.set_position_index(value=steer_t.float(), joint_ids=b.steer_ids)
                targets.set_velocity_index(value=wheel_t.float(), joint_ids=b.drive_ids)
            twist = torch.where(hold, 0.0, b.base.forward(now_s, now_w))
            pose = gb.integrate(pose, twist, PHYSICS_DT_S)
            place(pose, twist)
            if i == n_sub - 1:  # the rendering physics step counts as render, not base
                people()  # placed for the next observation
                torch.cuda.synchronize()
                tr = time.perf_counter()
            physics(render=i == n_sub - 1)
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        frames = rgb.cpu().numpy()
        tw, st, wh = twist.cpu().numpy(), steer.cpu().numpy(), wheel.cpu().numpy()
        for e in range(n):
            fields = safety.field_events(rng.hits(scan[e]))
            ppl = views[e]["people_pose"]
            xy = ppl[:, :2] if len(ppl) else np.array([[1e3, 1e3]])
            d_static, d_people = safety.clearance(odom[e], xy, pp.PED_R, static[e])
            goal_xy, phi, dist, progress, arrived = goal[e]
            row = {
                "t": t, "odom_pose": odom[e], "twist_fk": tw[e], "steer": st[e], "wheel_rate": wh[e],
                "scan": scan[e], "u_goal": out["u_goal"][e], "readout": out["readout"][e],
                "cmd_raw": out["raw"][e], "cmd_sat": out["cmd"][e], "cmd": cmd[e],
                "cmd_applied": np.zeros(3) if held is None else held[e], "dn_hz": out["dn_hz"][e],
                "columns": out["columns"][e], **views[e], "carrot": goal_xy,
                "goal_phi": phi, "goal_d": dist, "goal_f": f_c[e], "progress": progress, "arrived": arrived,
                "l0_protective": fields["protective"], "l0_warning": fields["warning"],
                "clearance_static": d_static, "clearance_people": d_people,
                "contact": min(d_static, d_people) <= 0,
                **({"obs": out["obs"][e]} if "obs" in out else {}),  # an IL-GRU arm's observation rows
            }  # fmt: skip
            contact[e] |= row["contact"]
            for key, val in row.items():
                rec[e].setdefault(key, []).append(val)
        for j, cam in enumerate(b.cams):
            images[cam.cam_id][:, k] = frames[:, j]
        if k % 50 == 0:
            sp.sample_own()
        ctl.tally(sec, out["times"], time.perf_counter() - t0, (t1 - t0) + (t4 - tr), tr - t3)
        if (contact | still).all():
            break
    torch.cuda.synchronize()
    sec["wall"] = time.perf_counter() - t_loop
    sec["pose_err"], sec["pose_err_xy_yaw"], sec["steps"] = pose_err, pose_ax.tolist(), k + 1
    sp.sample_own()
    arr = [cut({key: np.asarray(v) for key, v in r.items()} | {"route": p, "goal": g})
           for r, p, g in zip(rec, routes, goals, strict=True)]  # fmt: skip
    return arr, {key: x[:, : k + 1] for key, x in images.items()}, sec


def plain(x):
    """JSON-plain copy (tuples to lists, arrays to lists)."""
    return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, "tolist") else list(v)))


def save(sp, b, bundle, run: dict, env: int, v, arr: dict, images: dict, share: dict):
    """One environment's episode files and manifest (with how and where the episode ended); (name, summary
    metrics)."""
    from flybrain.connectome.sources import sha256_file
    from flybrain.provenance.run_card import git_state
    from flybrain.readout import hmc
    from sim.scenes import t1
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S

    name = f"e{env:02d}-{run['arm']}-{run['condition']}"
    out = sp.out_dir / name
    out.mkdir()
    n = len(arr["t"])
    for cid, im in images.items():
        np.savez_compressed(out / f"cam_{cid}.npz", images=im[:n], t=arr["t"])
    np.savez_compressed(out / "streams.npz", **arr, **scene_streams(v))
    arm = bundle.arms[run["arm"]]
    metrics, end = ctl.summary(arr, share, arm[0]), ending(arr)  # "arrived": the carrot's 0.3 m flag
    sha, dirty = git_state()
    manifest = {
        "run": sp.run_id, "episode": name, "arm": run["arm"], "condition": run["condition"],
        "room": f"{Path(run['twin_batch']).name}-e{env:02d}", "status": SMOKE,
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "environment": {"env_id": v.env_id, "condition": v.condition, "episode_seed": v.seed,
                        "variant": v.record()},
        "sources": {"input_map": bundle.cfg.input_map, "bundle": bundle.path.name,
                    "bundle_files": bundle.doc["files"], "twin_batch": run["twin_batch"],
                    "twin_usd": b.usd_path, "textures": b.textures, "git_sha": sha, "git_dirty": dirty},
        "parameters": {"control_period_s": CONTROL_PERIOD_S, "physics_dt_s": PHYSICS_DT_S,
                       "seconds": run["seconds"], "kappa_c_m": hmc.KAPPA_C, "v_cap_mps": hmc.V_CAP,
                       "tau_cmd_s": hmc.TAU_CMD, "cmd_delay_s": bundle.cfg.cmd_delay_s,
                       "lost_camera": bundle.cfg.conditions[run["condition"]], "g_fe": bundle.g_fe,
                       "flyvis_device": run["flyvis_device"], "environments": len(sp.args["envs"]),
                       "instance": arm[0], "readout": arm[1], "dagger_round": run.get("dagger_round", 0),
                       **({"n6_projection_seed": arm[2]} if arm[0] == ctl.N6 else {}),
                       **({"policy_sha256": bundle.doc["files"][f"policy_{run['arm']}.npz"]}
                          if arm[0] == ctl.IL_GRU else {}),
                       **({"stand_in": STAND_IN, "stand_in_seed": v.seed} if arm[0] == ctl.NAV2_STANDIN
                          else {}),
                       "seen": run.get("seen", []),
                       "people_yield": {**t1.CFG["people"]["yield"],
                                        "wall_clear_m": t1.CFG["people"]["wall_clear_m"]},
                       "core": run["core"],
                       "l0": {"fields_placeholder": safety.FIELDS},
                       "episode_ends_on": "the first contact or arrival within goal_m of the room's goal "
                                          "(PI decisions 6 and 18)",
                       "route": "the planner's path from the room's start to its goal (sim/scenes/route.py)",
                       "goal_m": nav.GOAL_M, "progress_at_arrival": "not snapped (PI decision 21)",
                       "readout_labels": bundle.doc.get("labels"),
                       "times": "1 / N of the batch's stage seconds over the steps this environment ran",
                       "rate_limit": "not applied: a_max, alpha_max unregistered (declared deviation)"},
        "metrics": metrics, "control_steps": n, **end,
        "files": {p.name: sha256_file(p) for p in sorted(out.glob("*.npz"))},
    }  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(plain(manifest), sort_keys=False), encoding="utf-8")
    return name, metrics | {"ended_by": end["ended_by"]}


# -- logging (project env) -----------------------------------------------------------------------------------


def load(run: Path) -> dict[str, dict]:
    """Episode name -> streams of a run directory."""
    return {
        m.parent.name: dict(np.load(m.parent / "streams.npz")) for m in sorted(run.glob("*/manifest.yaml"))
    }


def figure(runs: dict, matches: dict, *, theme: str = "light"):
    """Wall time per robot second by stage for each run (against A1 + A2); per-neuron mean DN rates of each
    batched environment against its one-environment run."""
    from flybrain.viz.figures import new_figure, ref_line
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    with theme_context(theme):
        fig = new_figure(theme, 12.0, 4.5)
        ax = fig.add_subplot(1, 2, 1)
        names = list(runs)
        left = np.zeros(len(names))
        for s, stage in enumerate(ctl.STAGES):
            v = np.array([runs[r]["stage_s_per_step"][stage] / (runs[r]["environments"] * ctl.FRAME_S)
                          for r in names])  # fmt: skip
            ax.barh(range(len(names)), v, left=left, color=p.series[s % len(p.series)], label=stage)
            left += v
        ref_line(ax, ctl.A1_A2_GPU_S, p, f"A1 + A2 ({ctl.A1_A2_GPU_S:g})", "x")
        ax.set_yticks(range(len(names)), [f"N = {runs[r]['environments']}" for r in names])
        ax.set_xlabel("wall s per robot s (shared card)")
        ax.set_title(f"Loop wall time by stage, {SMOKE.split(';')[0]}", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, ncol=4, loc="upper center",
                  bbox_to_anchor=(0.5, -0.2))  # fmt: skip
        ax = fig.add_subplot(1, 2, 2)
        for i, (name, (ra, rb)) in enumerate(matches.items()):
            ax.scatter(rb, ra, s=3, alpha=0.5, color=p.series[i % len(p.series)], label=name.split("-")[0])
        hi = max([float(max(a.max(), b.max())) for a, b in matches.values()] + [1.0])
        ax.plot([0, hi], [0, hi], color=p.ink_secondary, lw=0.8, ls="--")
        ax.set(xlabel="one environment: mean rate (Hz)", ylabel="batched: mean rate (Hz)")
        ax.set_title("DN pool, per-neuron mean rate per environment", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=6, ncol=2, loc="upper left", markerscale=3)
    return fig


def log(argv: list[str]) -> int:
    """MLflow (E3-closedloop): one run card for the batched runs, the one-environment runs and their match."""
    ap = argparse.ArgumentParser(description="log batched closed-loop runs")
    ap.add_argument("runs", nargs="+", type=Path, help="batched runs (the largest N draws the movie)")
    ap.add_argument("--single", nargs="*", type=Path, default=[], help="one-environment runs")
    a = ap.parse_args(argv)
    import mlflow

    from flybrain.provenance.run_card import default_tracking_uri, flat_metrics, log_run_card, plain_run_card
    from flybrain.viz.animate import animation_path
    from flybrain.viz.figures import log_figures, save_themed
    from sim.tasks.log_batch import rooms_figure, tiles_movie

    docs = {d.name: yaml.safe_load((d / "run.yaml").read_text()) for d in a.runs + a.single}
    status = {d.name: json.loads((d / "result.json").read_text())["status"] for d in a.runs + a.single}
    big = max(a.runs, key=lambda d: len(docs[d.name]["envs"]))
    single = {}
    for d in a.single:
        single.update(load(d))
    metrics: dict[str, float] = {}
    matches, scatter = {}, {}
    streams = load(big)
    for name, z in streams.items():
        if name in single:
            matches[name] = rate_match(z, single[name])
            scatter[name] = (z["dn_hz"].mean(0), single[name]["dn_hz"].mean(0))
    flat_metrics("match", matches, metrics)
    tps = {r: docs[r]["throughput"] for r in docs}
    flat_metrics("throughput", tps, metrics)
    config = {"run_id": f"e3-closedloop-batch-{big.name}", "paper": "A", "experiment": "E3", "status": SMOKE,
              "runs": {r: {"envs": d["envs"], "exit": status[r]} for r, d in docs.items()},
              "config": docs[big.name]["config"], "match_rule": MATCH}  # fmt: skip
    card = plain_run_card(config, engine="torch_csr_syncfree in isaacsim", task="T1", dt=1.0)
    run_id = log_run_card(card, experiment_name="E3-closedloop")
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.set_tag(run_id, "smoke", "true")
    report = {"throughput": tps, "match": matches, "exit": status}
    path = big / "match.yaml"
    path.write_text(yaml.safe_dump(plain(report), sort_keys=False), encoding="utf-8")
    client.log_artifact(run_id, str(path))
    paths = save_themed(
        figure, tps, scatter, experiment="E3_closedloop", run=big.name, name="closed_loop_batch"
    )
    eps = [(yaml.safe_load((big / n / "manifest.yaml").read_text()), z) for n, z in streams.items()]
    paths += save_themed(rooms_figure, eps, experiment="E3_closedloop", run=big.name, name="rooms")
    log_figures(paths, run_id, client=client)
    names = docs[big.name]["episodes"]
    movie = tiles_movie(big, names, ctl.FRAME_S, animation_path("E3-closedloop", big.name, "tiles"))
    log_figures([movie], run_id, artifact_path="animations", client=client)
    ok = sum(m["match"] for m in matches.values())
    print(f"logged {big.name} as MLflow run {run_id}; {ok} of {len(matches)} environments match; {movie}")
    return 0 if all(s == 0 for s in status.values()) else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["log"]:
        sys.exit(log(sys.argv[2:]))
    run()
