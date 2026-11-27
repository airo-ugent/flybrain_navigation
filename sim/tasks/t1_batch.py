"""T1 twin episodes in batches: N environments in one scene, each its own room; or ego-motion re-renders.

A smoke until the registration note is filed: no value here is registered. Isaac Lab environment, headless,
GPU 0. Environment i draws its T1 room from episode seed t1.seed(--split, --first + i), which refuses an index
outside the split's range, so a batch never crosses into the other list (sim/scenes/t1.py, PI decision 25:
floor plan, start and goal 10 to 25 m apart along the planner path, clutter, people, and the lights and
textures of --condition); its route and carrot are sim/scenes/route.py's. The MPPI teacher drives every
environment (PI decision 24; docs/04 sections 1.4 and 1.5; flybrain/teacher/drive.py): per 20 ms control step
it reads the floor plan plus both ray-cast scans as occupancy, the people's ground-truth states and the
carrot, and its command passes HM-c, the shared saturation and smoothing. Odd environment ids drive with DART
noise (20% of the command range), the clean label y recorded; the teacher's seed is the episode seed. Per
control step every environment's four fisheyes, both scans, the sonars, the base pose and the joint states are
read at once; in the four 5 ms physics steps the kinematic base update runs for all environments in torch on
the GPU (sim/tasks/gpu_base.py). The people walk their paths and yield to the robot (sim/scenes/people.Crowd,
the rule's values in t1_scenes.yaml): once per control step each environment's people step 20 ms against its
observed base pose, and are placed for the next observation. Command delay 0. An episode ends at its
first contact, else at its first step within 0.5 m of the goal, else at --seconds (90 s); the loop runs until
every environment has ended. L0 and the goal features follow after the loop from the recorded streams.

``--ego DIR ...`` re-renders recorded environment-episodes along their logged poses and steer angles
with clutter and people removed, walls, lights and textures kept (docs/04 section 1.9 item 7c); each to
its own length (an environment past its end holds its last pose).
``--scale 2`` renders the eyes at twice the map's 240 x 150 (the render parity check, docs/06 3.2).
``--still F`` holds every robot at its start pose and renders F frame pairs per phase (people parked,
frozen at t = 0, walking their paths as scripted, without the yield rule): the frame-to-frame change per
environment and camera, and whether a person's centre is in that camera's image, go to still.npz (render
noise against the number of environments).

Output: data/derived/twin_batches/<run>/ with batch.yaml and result.json, and per environment-episode
<run>-e<ii>/ (with --ego: <run>-e<ii>-ego-of-<episode>/): cam_C01.npz .. cam_C04.npz, streams.npz (the stream
names of the people episode 20261008T180823Z without the script's, plus y, twist_obs (the twist the teacher
read at the observation, which labels.label reads; twist_fk stays the twist after the step's physics),
people_pose (x, y, heading; float64) and people_vel (v_x, v_y) as the teacher read them at each control step
(the people's actual trajectories under the yield rule; both float64, and labels.label reads them, so the
label reproduces the driven command from step 0),
ended_by, goal, the route, env_id, condition and episode_seed), manifest.yaml (sources with the git commit and
dirty flag, parameters with the yield rule's values, the room, the teacher's seed, noise flag, ended_by and
end_t, file SHA-256) and
result.json (its checks). ``--dry`` and ``--still`` record no episodes; ``--dry`` measures only (batch.yaml
and result.json). Log with sim/tasks/log_batch.py; the teacher's quality bar with
scripts/teacher_quality_bar.py.

Memory: the images stay in RAM until the end, 6.9 MB per control step at 16 environments (31 GB for 90 s).

Run (licence accepted):
    export OMNI_KIT_ACCEPT_EULA=YES
    scripts/polite_run.sh -c 8 -m 48G -g 0 -- timeout 1200 ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python \
        sim/tasks/t1_batch.py --num_envs 2

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sim.randomisation.conditions import CONDITIONS  # noqa: E402
from sim.spike._common import GpuMonitor, Spike, preflight, run_guarded, start_app  # noqa: E402

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

BATCHES = REPO / "data" / "derived" / "twin_batches"
MAP_ID = "68d9cf1e77830221"
GPU_CAP_MIB = 12 * 1024  # this process's growth on its card (shared card; PI decision 56)
A2_ENV_STEPS_PER_S = 2000  # docs/04 section 3, ledger assumption A2
RECORDED = ("cmd_raw", "cmd", "y", "carrot", "progress", "steer_target", "wheel_target", "steer")
RECORDED += ("wheel_rate", "odom_pose", "twist_obs", "twist_fk", "scan", "sonar", "clearance_static")
RECORDED += ("clearance_people", "people_pose", "people_vel")  # people_*: NaN-padded to t1.PEOPLE_SLOTS

parser = argparse.ArgumentParser(description="T1 twin episodes in batches, or their ego-motion re-renders")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seconds", type=float, default=90.0, help="time limit (docs/04 1.4)")
parser.add_argument("--split", default="train", choices=("train", "eval"), help="episode seed list (t1.seed)")
parser.add_argument("--first", type=int, default=0, help="seed index of environment 0 in the split's list")
parser.add_argument("--condition", default="nominal", choices=sorted(CONDITIONS), help="render condition id")
parser.add_argument(
    "--spp", type=int, default=None, help="samples per pixel (default: sim/sensors/fisheye.py)"
)
parser.add_argument("--scale", type=int, default=1, help="render at this multiple of the map's resolution")
parser.add_argument("--dry", action="store_true", help="measure only; record nothing")
parser.add_argument("--still", type=int, default=0, help="frame pairs per phase on a still robot")
parser.add_argument("--ego", nargs="+", type=Path, default=None, help="environment-episodes to re-render")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True


class Batch(Spike):
    """A Spike writing to data/derived/twin_batches/<run>/, with per-environment checks and a 12 GB cap."""

    def __post_init__(self) -> None:
        self.out_dir = BATCHES / self.run_id
        self.out_dir.mkdir(parents=True, exist_ok=False)
        self.monitor = GpuMonitor().start()
        self.env_checks: dict[int, dict] = {}

    def env_check(self, name: str, per_env: dict, expected) -> None:
        """One check per environment (for its result.json); the batch check passes if all do."""
        for e, (ok, value) in per_env.items():
            self.env_checks.setdefault(e, {})[name] = {
                "passed": bool(ok),
                "value": value,
                "expected": expected,
            }
        bad = {e: v for e, (ok, v) in per_env.items() if not ok}
        self.check(name, not bad, bad or "every environment", expected)

    def gpu_checks(self) -> None:
        super().gpu_checks()
        own = self.metrics["gpu_memory"].get("growth_mib", {}).get(self.gpu)
        self.check(
            "gpu_growth_under_12GB", own is not None and own <= GPU_CAP_MIB, own, f"<= {GPU_CAP_MIB} MiB"
        )


spike = Batch("twin_batch", vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit


def cuda(values, dtype=None):
    import torch

    return torch.as_tensor(values, device="cuda:0", dtype=dtype or torch.float32)


def tensor(x):
    """An Isaac Lab buffer (ProxyArray or torch tensor) as a torch tensor."""
    return x.torch if hasattr(x, "torch") else x


# Debt (review 2026-10-09; change only with an Isaac run that confirms the manifests): sha256, plain and
# git_state duplicate connectome.sources.sha256_file, spike._common._plain and run_card.git_state (whose
# git_dirty also counts submodules; pydantic is in the Isaac venv); replay() wraps the yaw error inline
# like gpu_base.wrap.
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def plain(x):
    """JSON-plain copy (tuples to lists, arrays to lists)."""
    return json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, "tolist") else list(v)))


def git_state() -> dict:
    """The repository's commit and whether its tree is dirty (provenance by git, not by file bytes)."""

    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()

    return {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}


def variants_for_run(sp: Batch) -> list:
    """The environments' rooms: drawn from the seeds, or (--ego) redrawn from each source's manifest."""
    import yaml

    from sim.scenes.t1 import draw, seed

    if not args.ego:
        return [draw(i, seed(args.split, args.first + i), args.condition) for i in range(args.num_envs)]
    out = []
    docs = [yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8")) for d in args.ego]
    args.seconds = docs[0]["parameters"]["seconds"]
    for d, m in zip(args.ego, docs, strict=True):
        e = m["environment"]
        v = draw(e["env_id"], e["episode_seed"], e["condition"])
        same = plain(v.record()) == plain(e["variant"]) and m["parameters"]["seconds"] == args.seconds
        sp.check(f"ego_room_matches_source_{d.name}", same, d.name, "same room from the seeds, same length")
        out.append(v)
    return out


def build(sp: Batch, variants: list) -> SimpleNamespace:
    """The twin, its sensors and the people slots cloned per environment; then each room spawned."""
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    from sim.randomisation import textures
    from sim.scenes import people as pp
    from sim.scenes import t1 as V
    from sim.sensors import range as rng
    from sim.sensors.fisheye import SAMPLES_PER_PIXEL, camera_cfg, eye_cameras, read_map
    from sim.tasks.commands import PHYSICS_DT_S
    from sim.tasks.gpu_base import Base
    from sim.twin_import import twin_asset as ta
    from sim.twin_import.swerve import Swerve
    from sim.twin_import.urdf_model import UrdfModel

    doc = read_map()
    sp.check("input_map_id", doc["id"] == MAP_ID, doc["id"], MAP_ID)
    cams = eye_cameras(doc, args.scale)
    swerve = Swerve.from_urdf(ta.URDF)
    usd_path, rows = ta.convert_twin()
    errors = [r["follower"] + ": " + r["error"] for r in rows if "error" in r]
    sp.check("mimic_fix_applied", not errors, errors, [])
    tex = textures.build()
    spp = args.spp or SAMPLES_PER_PIXEL
    sp.metric("samples_per_pixel", spp)

    n = len(variants)
    base = f"{{ENV_REGEX_NS}}/Robot/{ta.BASE_LINK}"
    slots = [pp.Person(f"slot{i}", ((0, 0), (1, 0)), 1.0, 0.0, 0.0, c) for i, c in enumerate(V.PEOPLE_RGB)]
    statics = ["{ENV_REGEX_NS}/Wall_[^/]*", "{ENV_REGEX_NS}/Clutter_[^/]*"]
    joints = (UrdfModel.read(ta.URDF), swerve.steer_joints, swerve.drive_joints, (0.0, 0.0, 0.0))
    cfg = InteractiveSceneCfg(num_envs=n, env_spacing=V.SPACING)
    cfg.robot = ta.twin_cfg(usd_path, "{ENV_REGEX_NS}/Robot", *joints)
    for c in cams:
        setattr(cfg, c.cam_id, camera_cfg(c, f"{base}/{c.cam_id}", spp))
    people = pp.targets(len(slots))
    cfg.lidar = rng.ray_caster_cfg(base, rng.lidar_rays(), rng.LIDAR_RANGE_M, statics, people)
    cfg.sonar = rng.ray_caster_cfg(base, rng.sonar_rays(), rng.SONAR_RANGE_M, statics, people)
    for name, c in pp.people_cfgs(slots).items():
        c.init_state.pos = (0.0, 0.0, -20.0)
        setattr(cfg, name, c)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=PHYSICS_DT_S))
    t0 = time.time()
    scene = InteractiveScene(cfg)
    kept = {v.condition for v in variants}
    sp.check("one_condition_per_batch", len(kept) == 1, sorted(kept), "the dome light is shared")
    dome = sim_utils.DomeLightCfg(intensity=CONDITIONS[variants[0].condition].dome, color=(0.9, 0.9, 0.9))
    dome.func("/World/dome", dome)
    for e, v in enumerate(variants):
        V.spawn(f"/World/envs/env_{e}", v, str(tex), hide_clutter=bool(args.ego))
    sim.reset()
    sp.metric("scene_build_s", round(time.time() - t0, 2))
    robot = scene["robot"]
    names = list(robot.joint_names)
    origins = tensor(scene.env_origins).double()
    return SimpleNamespace(
        doc=doc, cams=cams, sim=sim, scene=scene, robot=robot, usd_path=usd_path, textures=tex, spp=spp,
        steer_ids=[names.index(j) for j in swerve.steer_joints],
        drive_ids=[names.index(j) for j in swerve.drive_joints],
        origins=origins, origins_np=origins.cpu().numpy(),
        peds=[scene[f"ped_{i}"] for i in range(V.PEOPLE_SLOTS)],
        base=Base(swerve.xy, swerve.wheel_radius, "cuda:0"), variants=variants,
    )  # fmt: skip


def write_people(b, poses: list | None) -> None:
    """Each environment's people at their poses ((N, 3) x, y, heading per environment); unused slots (all
    with None) 20 m below the floor."""
    import numpy as np

    from sim.scenes import people as pp

    pos = np.zeros((len(b.peds), len(b.variants), 7))
    pos[..., 2], pos[..., 6] = -20.0, 1.0
    for e in range(len(b.variants)):
        for i, (x, y, h) in enumerate(() if poses is None else poses[e]):
            pos[i, e] = (x, y, pp.PED_Z, 0.0, 0.0, math.sin(h / 2), math.cos(h / 2))
    pos[..., :3] += b.origins_np[None]
    for ped, rows in zip(b.peds, pos, strict=True):
        ped.write_root_pose_to_sim_index(root_pose=cuda(rows))


def step(b, render: bool) -> None:
    from sim.tasks.commands import PHYSICS_DT_S

    b.scene.write_data_to_sim()
    b.sim.step(render=render)
    b.scene.update(PHYSICS_DT_S)


def joints(b):
    """Steer angles and wheel rates (N, 4), measured."""
    data = b.robot.data
    return tensor(data.joint_pos)[:, b.steer_ids].double(), tensor(data.joint_vel)[:, b.drive_ids].double()


def observe(b, m: dict, k: int, images: dict | None):
    """Read every environment's cameras (into images[cam][:, k], or their mean into m), scans
    (N, 2, 1651), sonars (N, 8) and planar pose (N, 3); track the base-height and camera-pose errors."""
    import numpy as np

    from sim.sensors import range as rng
    from sim.tasks.gpu_base import yaw

    t0 = time.time()
    for c in b.cams:
        rgb = tensor(b.scene[c.cam_id].data.output["rgb"])[..., :3]
        if images is None:
            m["mean_grey"].append(rgb.float().mean().item())
        else:
            images[c.cam_id][:, k] = rgb.cpu().numpy()
    t1 = time.time()
    n = len(b.variants)
    scan = rng.ranges(b.scene["lidar"]).reshape(n, len(rng.LIDARS), rng.N_LIDAR).astype(np.float32)
    son = rng.ranges(b.scene["sonar"]).reshape(n, len(rng.SONARS), rng.N_SONAR_RAYS).min(axis=2)
    m["t_render"] += t1 - t0
    m["t_ray"] += time.time() - t1
    rp = tensor(b.robot.data.root_pose_w).double()
    rel = (rp[:, :3] - b.origins).cpu().numpy()
    odom = np.stack([rel[:, 0], rel[:, 1], yaw(rp[:, 3:7]).cpu().numpy()], 1)
    m["z_err"] = max(m["z_err"], float(np.abs(rel[:, 2]).max()))
    if k in (1, 100):  # each camera's optical origin = base pose (+) its offset in base_link
        ca, sa = np.cos(odom[:, 2]), np.sin(odom[:, 2])
        for c in b.cams:
            got = tensor(b.scene[c.cam_id].data.pos_w).double().cpu().numpy() - b.origins_np
            x, y = odom[:, 0] + ca * c.pos[0] - sa * c.pos[1], odom[:, 1] + sa * c.pos[0] + ca * c.pos[1]
            m["cam_err"] = max(m["cam_err"], float(np.abs(got - np.c_[x, y, np.full(n, c.pos[2])]).max()))
    return scan, son.astype(np.float32), odom


def timings() -> dict:
    keys = ("t_render", "t_ray", "t_people", "t_physics", "t_teacher", "pose_err", "z_err", "cam_err")
    return {**dict.fromkeys(keys, 0.0), "mean_grey": []}


def floor_bounds(v):
    """The floor plan's grid bounds (x0, y0, x1, y1): the room plus 0.5 m."""
    import numpy as np

    return np.array([-1, -1, 1, 1]) * (np.tile(v.size, 2) / 2 + 0.5)


def drivers(variants: list) -> list:
    """Each environment's teacher (flybrain/teacher/drive.py): seed = episode seed, DART on odd ids."""
    from flybrain.teacher import drive as td
    from sim.sensors import range as rng

    origins = [xyz[:2] for xyz, _ in rng.LIDARS.values()]
    return [td.Driver(v.floor_rects(), floor_bounds(v), origins, v.seed, td.noised(v.env_id))
            for v in variants]  # fmt: skip


def drive(b) -> tuple[dict, dict | None, dict]:
    """Run every environment's teacher-driven episode until each has ended; return the recorded streams
    (N, T, ...) with ``end`` (N,) the last step and ``ended_by`` (N,), the images (to T), the timings."""
    import numpy as np
    import torch

    from flybrain.readout import hmc
    from flybrain.teacher import drive as td
    from sim.scenes import people as pp
    from sim.scenes import route
    from sim.scenes import t1 as V
    from sim.sensors import range as rng
    from sim.tasks import gpu_base as gb
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S

    n, n_ctrl = len(b.variants), round(args.seconds / CONTROL_PERIOD_S)
    n_sub = round(CONTROL_PERIOD_S / PHYSICS_DT_S)
    azimuth = rng.lidar_azimuth()
    static = [safety.obstacles(v.walls, v.clutter) for v in b.variants]
    far = np.array([[1e3, 1e3]])  # no people
    carrots = [route.Carrot(r) for r in b.routes]
    goals = [np.asarray(v.goal[:2], float) for v in b.variants]
    pose = cuda([v.start for v in b.variants], torch.float64)
    twist = torch.zeros_like(pose)

    def place(pose, twist):
        b.robot.write_root_pose_to_sim_index(root_pose=gb.root_pose(pose, b.origins).float())
        b.robot.write_root_velocity_to_sim_index(root_velocity=gb.root_velocity(pose, twist).float())

    crowds = [V.crowd(v, CONTROL_PERIOD_S) for v in b.variants]

    def slots(rows):  # (PEOPLE_SLOTS, C), NaN where no person
        out = np.full((V.PEOPLE_SLOTS, rows.shape[1]), np.nan)
        out[: len(rows)] = rows
        return out

    def teach(driver, job):  # an ended environment brakes to a stand
        return driver.step(*job) if job else (np.zeros(2), np.zeros(2))

    place(pose, twist)
    write_people(b, [c.pose for c in crowds])
    step(b, render=True)  # warm-up: the sensors see the episode's first poses
    cmd = np.zeros((n, 3))
    targets = b.robot.actuators.target_command
    rec = {k: [] for k in RECORDED}
    shape = (n, n_ctrl, b.cams[0].height, b.cams[0].width, 3)
    images = None if args.dry else {c.cam_id: np.zeros(shape, np.uint8) for c in b.cams}
    m = timings()
    end, ended_by = np.full(n, n_ctrl - 1), np.full(n, "time", dtype=object)
    active = np.ones(n, bool)
    pose_err = torch.zeros((), device="cuda:0", dtype=torch.float64)
    pool = ThreadPoolExecutor(8)
    torch.cuda.synchronize()
    t_loop = time.time()
    for k in range(n_ctrl):
        scan, son, odom = observe(b, m, k, images)
        d = cuda(odom, torch.float64) - gb.integrate(pose, twist, PHYSICS_DT_S)  # physics moved pose by twist
        pose_err = torch.maximum(pose_err, torch.cat([d[:, :2], gb.wrap(d[:, 2:])], 1).abs().max())
        steer, wheel = joints(b)
        t0 = time.time()
        now = [c.pose[:, :2] for c in crowds]
        people = [td.people_states(now[e], crowds[e].prev) for e in range(n)]
        ppl_pose = np.array([slots(c.pose) for c in crowds])
        ppl_vel = np.array([slots(c.velocity()) for c in crowds])
        clear = np.array([safety.clearance(odom[e], now[e] if len(now[e]) else far, pp.PED_R, static[e])
                          for e in range(n)])  # fmt: skip
        tw_obs = twist.cpu().numpy()  # the measured twist at the observation: the teacher's, labels.label's
        tw = tw_obs[:, [0, 2]]
        goal = [c.step(p) for c, p in zip(carrots, odom, strict=True)]  # (carrot, phi, d, progress, arrived)
        carrot = np.array([g[0] for g in goal])
        jobs = [(k, odom[e], tw[e], carrot[e], scan[e], azimuth, people[e]) if active[e] else None
                for e in range(n)]  # fmt: skip
        u, y = (np.array(c) for c in zip(*pool.map(teach, b.drivers, jobs), strict=True))
        for e in np.flatnonzero(active):  # the step that ends an episode is its last recorded one
            why = td.end(odom[e], goals[e], clear[e].min())
            if why:
                end[e], ended_by[e], active[e] = k, why, False
        m["t_teacher"] += time.time() - t0
        t1 = time.time()
        for c, p in zip(crowds, odom, strict=True):  # the people's next poses, against this step's base pose
            c.step(p)
        m["t_people"] += time.time() - t1
        raw = hmc.hm_c(hmc.saturate(u))
        cmd = hmc.smooth(cmd, raw, CONTROL_PERIOD_S)
        t0 = time.time()
        for i in range(n_sub):
            now_s, now_w = joints(b)
            if i == 0:  # the command arrives (delay 0): steer and drive targets from the inverse kinematics
                steer_t, wheel_t = b.base.inverse(cuda(cmd, torch.float64), now_s)
                targets.set_position_index(value=steer_t.float(), joint_ids=b.steer_ids)
                targets.set_velocity_index(value=wheel_t.float(), joint_ids=b.drive_ids)
            twist = b.base.forward(now_s, now_w)
            pose = gb.integrate(pose, twist, PHYSICS_DT_S)
            place(pose, twist)
            if i == n_sub - 1:  # the sensors are read at control steps only: people placed for the next
                t1 = time.time()
                write_people(b, [c.pose for c in crowds])
                m["t_people"] += time.time() - t1
            step(b, render=i == n_sub - 1)
        m["t_physics"] += time.time() - t0
        row = (raw, cmd, y, carrot, [g[3] for g in goal], steer_t, wheel_t, steer, wheel, odom, tw_obs, twist)
        row += (scan, son, clear[:, 0], clear[:, 1], ppl_pose, ppl_vel)
        for key, val in zip(RECORDED, row, strict=True):
            rec[key].append(val.cpu().numpy() if hasattr(val, "cpu") else np.array(val))
        if not active.any():
            break
    pool.shutdown()
    torch.cuda.synchronize()
    m["wall"], m["pose_err"] = time.time() - t_loop, pose_err.item()
    arr = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in rec.items()}
    arr["t"] = np.arange(len(rec["cmd"])) * CONTROL_PERIOD_S
    arr["end"], arr["ended_by"] = end, ended_by
    if images is not None:
        images = {c: im[:, : len(arr["t"])] for c, im in images.items()}
    return arr, images, m


def replay(b) -> tuple[dict, dict, dict]:
    """Re-render the --ego sources along their logged poses and steer angles (no clutter, no people)."""
    import numpy as np
    import torch

    from sim.tasks import gpu_base as gb
    from sim.tasks.commands import CONTROL_PERIOD_S

    logs = [dict(np.load(d / "streams.npz")) for d in args.ego]
    n, n_ctrl = len(logs), max(len(z["t"]) for z in logs)

    def held(key):  # (T, N, ...): each source to the longest, holding its last row
        return np.stack([np.concatenate([z[key], np.repeat(z[key][-1:], n_ctrl - len(z[key]), 0)])
                         for z in logs], 1)  # fmt: skip

    poses, steers = cuda(held("odom_pose"), torch.float64), cuda(held("steer"))
    write_people(b, None)
    shape = (n, n_ctrl, b.cams[0].height, b.cams[0].width, 3)
    images = {c.cam_id: np.zeros(shape, np.uint8) for c in b.cams}
    rec = {"scan": [], "sonar": [], "odom_pose": []}
    m = timings()
    torch.cuda.synchronize()
    t_loop = time.time()
    for k in range(n_ctrl):
        t0 = time.time()
        b.robot.write_root_pose_to_sim_index(root_pose=gb.root_pose(poses[k], b.origins).float())
        b.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device="cuda:0"))
        b.robot.write_joint_position_to_sim_index(position=steers[k], joint_ids=b.steer_ids)
        b.robot.actuators.target_command.set_position_index(value=steers[k], joint_ids=b.steer_ids)
        step(b, render=True)
        m["t_physics"] += time.time() - t0
        scan, son, odom = observe(b, m, k, images)
        d = odom - poses[k].cpu().numpy()
        d[:, 2] = np.remainder(d[:, 2] + math.pi, 2 * math.pi) - math.pi
        m["pose_err"] = max(m["pose_err"], float(np.abs(d).max()))
        for key, val in zip(rec, (scan, son, odom), strict=True):
            rec[key].append(val)
    torch.cuda.synchronize()
    m["wall"] = time.time() - t_loop
    arr = {k: np.swapaxes(np.asarray(v), 0, 1) for k, v in rec.items()}
    arr["t"] = np.arange(n_ctrl) * CONTROL_PERIOD_S
    arr["end"] = np.array([len(z["t"]) - 1 for z in logs])
    return arr, images, m


def still(sp: Batch, b) -> None:
    """Robots held at their start poses; per phase (people parked, frozen at t = 0, walking) args.still
    frame pairs: mean absolute change (grey levels) per environment, camera and pair, and whether a
    person's centre projects into that camera's image in the pair's second frame (no occlusion test)."""
    import numpy as np
    import torch

    from sim.scenes import people as pp
    from sim.sensors.fisheye import sees
    from sim.tasks import gpu_base as gb
    from sim.tasks.commands import CONTROL_PERIOD_S

    n, f = len(b.variants), args.still
    pose = cuda([v.start for v in b.variants], torch.float64)
    phases = ("parked", "frozen", "walking")
    change = np.zeros((3, n, len(b.cams), f), np.float32)
    inview = np.zeros((3, n, len(b.cams), f), bool)
    torch.cuda.synchronize()
    t_loop = time.time()
    for ph, phase in enumerate(phases):
        prev = None
        for k in range(f + 1):
            t = k * CONTROL_PERIOD_S if phase == "walking" else 0.0
            hide = phase == "parked"
            write_people(b, None if hide else [[pp.pose(p, t) for p in v.people] for v in b.variants])
            b.robot.write_root_pose_to_sim_index(root_pose=gb.root_pose(pose, b.origins).float())
            b.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device="cuda:0"))
            step(b, render=True)
            rgb = torch.stack(
                [tensor(b.scene[c.cam_id].data.output["rgb"])[..., :3] for c in b.cams], 1
            ).short()
            if prev is not None:
                change[ph, :, :, k - 1] = (rgb - prev).abs().float().mean(dim=(2, 3, 4)).cpu().numpy()
                for e, v in enumerate(b.variants):
                    if phase == "parked" or not v.people:
                        continue
                    x0, y0, h = v.start  # room frame to base_link: rotate by -h about the start
                    d = np.array([pp.pose(p, t)[:2] for p in v.people]) - (x0, y0)
                    rot = np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]])
                    pts = np.c_[d @ rot, np.full(len(d), pp.PED_Z)]
                    inview[ph, e, :, k - 1] = [sees(cam, pts).any() for cam in b.cams]
            prev = rgb
    torch.cuda.synchronize()
    wall = time.time() - t_loop
    sp.metric("loop_wall_s", round(wall, 2))
    sp.metric("env_steps_per_s", round(n * 3 * (f + 1) / wall, 3))
    for ph, phase in enumerate(phases):
        sp.metric(f"still_change_grey_{phase}_by_env", np.round(change[ph].mean(axis=(1, 2)), 3))
    sp.check("still_images_change", bool((change > 0).any()), float(change.max()), "> 0 grey levels")
    np.savez_compressed(sp.out_dir / "still.npz", change=change, inview=inview, phases=np.array(phases),
                        cams=np.array([c.cam_id for c in b.cams]))  # fmt: skip


def episode(v, arr: dict, e: int) -> dict:
    """Environment e's streams to its end step: the recorded ones, then L0, the goal features and contact."""
    import numpy as np

    from flybrain.readout.goal import goal_features
    from flybrain.teacher.labels import carrot_polar
    from sim.sensors import range as rng
    from sim.tasks import safety

    n = arr["end"][e] + 1
    z = {k: arr[k][e, :n] for k in RECORDED}
    z["people_pose"] = z["people_pose"][:, : len(v.people)]  # float64: labels difference it over 0.02 s
    z["people_vel"] = z["people_vel"][:, : len(v.people)]  # float64: labels read it as the teacher did
    z["t"] = arr["t"][:n]
    z["cmd_applied"] = z["cmd"]  # delay 0
    fields = [safety.field_events(rng.hits(s)) for s in z["scan"]]
    phi, d = carrot_polar(z["odom_pose"], z["carrot"])
    z.update(goal_phi=phi, goal_d=d, goal_f=goal_features(phi, d))
    z.update({f"l0_{k}": np.array([f[k] for f in fields]) for k in ("protective", "warning")})
    z["contact"] = np.minimum(z["clearance_static"], z["clearance_people"]) <= 0.0
    z["ended_by"] = np.array(arr["ended_by"][e], dtype=str)
    return z


def checks(sp: Batch, b, arr: dict, images: dict | None, m: dict, eps: list) -> None:
    """Throughput against A2; pose, camera, scan-against-model, image, length and speed checks."""
    import numpy as np

    n_ctrl = len(arr["t"])
    throughput(sp, len(b.variants), n_ctrl, m)
    if images is None:
        sp.metric("mean_grey", float(np.mean(m["mean_grey"])))
        return
    sensor_checks(sp, b, arr, images)
    if args.ego:
        ego_checks(sp, images)
    else:
        episode_checks(sp, b, images, eps)


def throughput(sp: Batch, n: int, n_ctrl: int, m: dict) -> None:
    """Rates against A2, the loop's time split, and the base-pose and camera-pose checks."""
    wall = m["wall"]
    sp.metric("environments", n)
    sp.metric("control_steps", n_ctrl)
    sp.metric("loop_wall_s", round(wall, 2))
    sp.metric("control_steps_per_s", round(n_ctrl / wall, 4))
    sp.metric("env_steps_per_s", round(n * n_ctrl / wall, 3))
    sp.metric("env_steps_per_s_over_A2", round(n * n_ctrl / wall / A2_ENV_STEPS_PER_S, 5))
    sp.metric("camera_frames_per_s", round(4 * n * n_ctrl / wall, 2))
    sp.metric("real_time_factor_per_env", round(n_ctrl * 0.02 / wall, 4))
    for key in ("t_render", "t_ray", "t_people", "t_physics", "t_teacher"):
        sp.metric(f"{key[2:]}_s", round(m[key], 2))
    sp.check("base_pose_follows_writes", m["pose_err"] <= 1e-4, m["pose_err"], "<= 1e-4 m or rad")
    sp.check("base_on_floor", m["z_err"] <= 1e-4, m["z_err"], "<= 1e-4 m")
    sp.check(
        "cameras_follow_base_link_1mm", m["cam_err"] <= 1e-3, m["cam_err"], "<= 0.001 m, steps 1 and 100"
    )


def sensor_checks(sp: Batch, b, arr: dict, images: dict) -> None:
    """Scans against the 2D scene model, scans non-empty, images not constant; grey and noise levels."""
    import numpy as np

    from sim.sensors import range as rng

    n, n_ctrl = len(b.variants), len(arr["t"])
    fit = {}
    for e, v in enumerate(b.variants):
        poses = arr["odom_pose"][e, ::50]
        people = [None] * len(poses) if args.ego else arr["people_pose"][e, ::50, : len(v.people)]
        want = np.stack([rng.model_scan(p, *v.scan_shapes(q)) for p, q in zip(poses, people, strict=True)])
        got = arr["scan"][e, ::50]
        err = np.where(np.isinf(want) & np.isinf(got), 0.0, np.abs(want - got))  # inf where one side misses
        share = round(float((err <= 0.01).mean()), 5)
        fit[e] = (share >= 0.99, share)
    what = "walls only" if args.ego else "walls, clutter and people"
    sp.env_check(
        "scan_matches_scene_model", fit, f">= 0.99 of rays within 1 cm of the 2D scene ({what}), each 1 s"
    )
    hit = {e: (bool((np.isfinite(arr["scan"][e]).mean(axis=2) > 0.5).all()), None) for e in range(n)}
    sp.env_check("both_scans_nonempty_every_step", hit, "> 0.5 of rays hit, every step")
    std = {
        e: min(float(im[e].reshape(n_ctrl, -1).std(axis=1).min()) for im in images.values()) for e in range(n)
    }
    sp.env_check(
        "every_image_not_constant", {e: (s > 1.0, round(s, 2)) for e, s in std.items()}, "> 1 grey level"
    )
    grey = {e: round(float(np.mean([im[e].mean() for im in images.values()])), 2) for e in range(n)}
    sp.metric("mean_grey_by_env", grey)


def ego_checks(sp: Batch, images: dict) -> None:
    """Every re-rendered environment-episode looks different from its source (clutter and people gone)."""
    import numpy as np

    diff = {}
    for e, d in enumerate(args.ego):
        src = {c: np.load(d / f"cam_{c}.npz")["images"] for c in images}
        diff[e] = round(float(np.mean([np.abs(images[c][e, : len(src[c])].astype(np.int16) - src[c]).mean()
                                       for c in src])), 2)  # fmt: skip
    sp.env_check(
        "ego_frames_differ_from_source", {e: (x > 1.0, x) for e, x in diff.items()}, "> 1 grey level"
    )


def episode_checks(sp: Batch, b, images: dict, eps: list) -> None:
    """Rooms differ, episodes end by the rule under the speed cap; how they ended, tracking and clearances
    (the teacher's quality bar is scripts/teacher_quality_bar.py's, reported, not enforced here)."""
    import numpy as np

    from flybrain.metrics.navigation import ARRIVAL
    from flybrain.readout.hmc import V_CAP
    from sim.tasks.commands import CONTROL_PERIOD_S

    n = len(b.variants)
    first = images["C01"][:, 0].astype(np.float32)
    gap = min((float(np.abs(first[i] - first[j]).mean()) for i in range(n) for j in range(i)), default=np.inf)
    sp.check("rooms_look_different", gap > 2.0, round(gap, 2), "> 2 grey levels between first C01 frames")
    rule = {}
    for e, z in enumerate(eps):
        why = str(z["ended_by"])
        full = len(z["t"]) == round(args.seconds / CONTROL_PERIOD_S)
        ok = {"contact": z["contact"][-1] and z["contact"].sum() == 1, ARRIVAL: not z["contact"].any(),
              "time": not z["contact"].any() and full}[why]  # fmt: skip
        rule[e] = (bool(ok), [why, len(z["t"])])
    sp.env_check("ends_by_the_rule", rule, "first contact, else goal (0.5 m), else the time limit")
    sp.metric("ended_by", {e: str(z["ended_by"]) for e, z in enumerate(eps)})
    sp.metric("end_t_s", {e: float(z["t"][-1]) for e, z in enumerate(eps)})
    speed = {e: round(float(np.hypot(*z["cmd"][:, :2].T).max()), 4) for e, z in enumerate(eps)}
    sp.env_check("speed_cap_0p4", {e: (s <= V_CAP + 1e-9, s) for e, s in speed.items()}, f"<= {V_CAP} m/s")
    track = np.concatenate([np.abs(z["twist_fk"] - z["cmd"]) for z in eps])
    sp.metric("twist_tracking_abs_err_median", np.median(track, axis=0))
    sp.metric("twist_tracking_abs_err_p95", np.percentile(track, 95, axis=0))
    for key in ("clearance_static", "clearance_people"):
        sp.metric(f"{key}_min_m", {e: round(float(z[key].min()), 3) for e, z in enumerate(eps)})
    sp.metric("l0_protective_steps", {e: int(z["l0_protective"].sum()) for e, z in enumerate(eps)})
    sp.metric("people", {e: len(v.people) for e, v in enumerate(b.variants)})
    sp.metric("clutter", {e: len(v.clutter) for e, v in enumerate(b.variants)})


def save(sp: Batch, b, images: dict, eps: list) -> None:
    """Per environment-episode (none with --dry): camera files, streams.npz, manifest.yaml, result.json;
    then batch.yaml."""
    import numpy as np
    import yaml

    from flybrain.metrics.navigation import GOAL_M
    from flybrain.readout import hmc
    from flybrain.teacher import mppi
    from flybrain.teacher.labels import PARAMS
    from sim.scenes import t1 as V
    from sim.sensors import range as rng
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S
    from sim.twin_import.twin_asset import URDF

    sources = {
        "urdf": str(URDF.relative_to(REPO)), "urdf_sha256": sha256(URDF), "input_map": MAP_ID,
        "input_map_calibration_sha256": b.doc["calibration_sha256"], "twin_usd": b.usd_path,
        "textures": b.textures.name, **git_state(),
    }  # fmt: skip
    cams = {c.cam_id: {"f": c.f, "cx": c.cx, "cy": c.cy, "k": c.k, "pos": c.pos, "quat_xyzw": c.quat_xyzw}
            for c in b.cams}  # fmt: skip
    params = {
        "control_period_s": CONTROL_PERIOD_S, "physics_dt_s": PHYSICS_DT_S, "seconds": args.seconds,
        "kappa_c_m": hmc.KAPPA_C, "v_cap_mps": hmc.V_CAP,
        "tau_cmd_s": hmc.TAU_CMD, "cmd_delay_s": 0.0, "samples_per_pixel": b.spp, "render_scale": args.scale,
        "sonar_half_angle_deg": rng.SONAR_HALF_ANGLE_DEG, "sonar_range_m": rng.SONAR_RANGE_M,
        "lidar_range_m": rng.LIDAR_RANGE_M, "num_envs": len(b.variants), "cameras": cams,
        "l0": {"footprint_m": safety.FOOTPRINT, "fields_placeholder": safety.FIELDS, "ends_on": "contact"},
        "teacher": {"params": PARAMS, "dart_sd": mppi.DART_SD, "dart_on": "odd env ids",
                    "seed": "episode seed", "end_rule": f"contact, else {GOAL_M} m from the goal, else time"},
        "people_yield": {**V.CFG["people"]["yield"], "wall_clear_m": V.CFG["people"]["wall_clear_m"]},
        "status": "smoke: no value registered until the registration note is filed",
    }  # fmt: skip

    def one(e: int) -> str:
        v, z = b.variants[e], eps[e]
        name = f"{sp.run_id}-e{e:02d}" + (f"-ego-of-{args.ego[e].name}" if args.ego else "")
        out = sp.out_dir / name
        out.mkdir()
        for cid, im in images.items():
            np.savez_compressed(out / f"cam_{cid}.npz", images=im[e, : len(z["t"])], t=z["t"])
        scene = {
            "lidar_azimuth": rng.lidar_azimuth(),
            "lidar_names": np.array(list(rng.LIDARS)), "sonar_names": np.array(list(rng.SONARS)),
            "people_names": np.array([] if args.ego else [p.name for p in v.people], dtype=str),  # hidden
            "route": b.routes[e], "goal": np.asarray(v.goal[:2], float),
            "lidar_origin": np.array([xyz[:2] for xyz, _ in rng.LIDARS.values()]),
            "floor_rects": v.floor_rects(),
            "floor_bounds": floor_bounds(v),
            "field_protective": safety.FIELDS["protective"], "field_warning": safety.FIELDS["warning"],
            "outline": safety.OUTLINE, "env_id": v.env_id, "condition": v.condition,
            "episode_seed": v.seed,
        }  # fmt: skip
        np.savez_compressed(out / "streams.npz", **z, **scene)
        env = {"env_id": v.env_id, "condition": v.condition, "episode_seed": v.seed, "variant": v.record()}
        manifest = {
            "run": name, "batch": sp.run_id, "created_utc": now(),
            "sources": sources, "parameters": params, "environment": env,
            "files": {p.name: sha256(p) for p in sorted(out.glob("*.npz"))},
        }  # fmt: skip
        if not args.ego:
            manifest["teacher"] = {"seed": b.drivers[e].seed, "noise": b.drivers[e].noise,
                                   "ended_by": str(z["ended_by"]), "end_t": float(z["t"][-1])}  # fmt: skip
        else:
            src = args.ego[e]
            manifest["ego_motion"] = {
                "source_episode": src.name,
                "source_files": yaml.safe_load((src / "manifest.yaml").read_text())["files"],
                "removed": "clutter and people (walls, lights and textures kept)",
                "replayed": "odom_pose and steer",
            }  # fmt: skip
        (out / "manifest.yaml").write_text(yaml.safe_dump(plain(manifest), sort_keys=False), encoding="utf-8")
        own = sp.env_checks.get(e, {})
        res = {"run_id": name, "batch": sp.run_id, "status": int(not all(c["passed"] for c in own.values())),
               "gpu": sp.gpu, "checks": own}  # fmt: skip
        (out / "result.json").write_text(json.dumps(plain(res), indent=2) + "\n", encoding="utf-8")
        return name

    with ThreadPoolExecutor(8) as pool:
        names = [] if images is None else list(pool.map(one, range(len(b.variants))))
    batch = {
        "run": sp.run_id, "created_utc": now(),
        "mode": "ego" if args.ego else "dry" if args.dry else "still" if args.still else "episodes",
        "condition": None if args.ego else args.condition,
        "split": None if args.ego else args.split, "first": None if args.ego else args.first,
        "sources": sources, "parameters": params, "episodes": names,
        "ego_sources": [str(d) for d in args.ego or ()],
    }  # fmt: skip
    (sp.out_dir / "batch.yaml").write_text(yaml.safe_dump(plain(batch), sort_keys=False), encoding="utf-8")
    sp.metric("episodes", names)


def body(sp: Batch) -> None:
    from sim.scenes import route

    variants = variants_for_run(sp)
    sp.metric(
        "rooms", [[v.env_id, v.family, v.shape, v.condition, v.seed, round(v.path_m, 2)] for v in variants]
    )
    b = build(sp, variants)
    if args.still:
        still(sp, b)
        save(sp, b, None, [])
        return
    b.drivers = drivers(variants)
    b.routes = [route.of_room(v) for v in variants]
    arr, images, m = replay(b) if args.ego else drive(b)
    if args.ego:
        n = arr["end"] + 1
        eps = [{"t": arr["t"][: n[e]], **{k: arr[k][e, : n[e]] for k in ("odom_pose", "scan", "sonar")}}
               for e in range(len(variants))]  # fmt: skip
    else:
        eps = [] if args.dry else [episode(v, arr, e) for e, v in enumerate(variants)]
    checks(sp, b, arr, images, m, eps)
    save(sp, b, images, eps)


run_guarded(spike, body)
