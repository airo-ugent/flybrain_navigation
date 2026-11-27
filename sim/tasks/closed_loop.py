"""Closed loop in process (docs/06 section 3.1 mode 2): the twin, the front end, a core and its readout in
lockstep, one environment, every 20 ms control step on one GPU. A smoke, not a result.

Isaac Lab environment, headless, GPU 0. One room per run: ``--room people`` (the sprint 6 room with its three
walkers and route) or ``--room batch`` (one nominal room of the 16-room batch, redrawn from its seeds: one
environment instead of sixteen, so its world-space textures differ from the batch render). For every arm
(connectome, N1, goal: u_goal alone) and condition (nominal, T4.1: the lost-camera W) one episode from the
room's start: per control step the four eyes are read, the carrot's goal features computed, the controller
(sim/tasks/controller.py) returns the saturated (v_x, omega), HM-c and smoothing (tau_cmd 40 ms) follow and
the twist goes down the command path (the injection hook, delay from the config); four 5 ms physics steps
move the kinematic base (sim/tasks/gpu_base.py) and the people. L0 is a logger: the placeholder fields mark
the failure time, a contact ends the episode. Stage wall times are measured with a device synchronisation at
each boundary (render, sampler, flyvis, currents, core, readout, base, other).

Declared deviation: the docs/05 6.7 rate limit (|dv| <= a_max T, |domega| <= alpha_max T) is not applied,
as in the twin campaign and the teacher whose labels the readout is fitted on: a_max and alpha_max are not
registered (docs/02: measured by system identification). Stream instants: odom_pose, scan, sonar, steer,
wheel_rate, people_pose and the commands are at t_k; twist_fk is the forward kinematics of the last
physics substep (joints at t_k + 15 ms), as in sim/tasks/t1_episode.py, whose contract labels.py reads.

Output: data/derived/closed_loop/<run>/ with result.json (checks, metrics) and per episode
<room>-<arm>-<condition>/: cam_C01.npz .. cam_C04.npz, streams.npz, manifest.yaml (sources, git state,
bundle, parameters, file SHA-256). Log with ``uv run --frozen python -m sim.tasks.log_closed_loop <run dir>``.

Run (licence accepted; the bundle first, see experiments/E3_closedloop/closed_loop.yaml):
    scripts/polite_run.sh -c 6 -m 48G -g 0 -t closed-loop -- env OMNI_KIT_ACCEPT_EULA=YES timeout 3600 \
        ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python sim/tasks/closed_loop.py --room people

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sim.spike._common import GpuMonitor, Spike, preflight, run_guarded, start_app  # noqa: E402
from sim.tasks import controller as ctl  # noqa: E402
from sim.tasks.controller import cuda  # noqa: E402
from sim.tasks.rl_env import tensor  # noqa: E402

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

OUT = REPO / "data" / "derived" / "closed_loop"
CONFIG = REPO / "experiments" / "E3_closedloop" / "closed_loop.yaml"
BATCH_ROOM = REPO / "data" / "derived" / "twin_batches" / "20261009T083448Z" / "20261009T083448Z-e00"
GPU_CAP_MIB = 8 * 1024  # this task's peak (shared card, two sprint tasks)
SMOKE = "closed-loop smoke in process, not a result; stand-ins for the PI's open decisions"

parser = argparse.ArgumentParser(description="closed loop in process (docs/06 3.1 mode 2)")
parser.add_argument("--room", choices=("people", "batch"), default="people")
parser.add_argument("--seconds", type=float, default=30.0)
parser.add_argument("--arms", nargs="+", default=["connectome", "N1", "goal"])
parser.add_argument("--conditions", nargs="+", default=["nominal", "T4.1"])
parser.add_argument("--bundle", type=Path, required=True, help="data/derived/closed_loop_bundle/<hash>")
parser.add_argument("--flyvis-device", default="cpu", help="flyvis device (cpu: pinned)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True


class Run(Spike):
    """A Spike writing to data/derived/closed_loop/<run>/ with an 8 GB cap on this process's GPU memory."""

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
        self.metric("own_gpu_peak_mib", self.own_peak_mib)
        own = self.own_peak_mib
        self.check("own_gpu_under_8GB", 0 < own <= GPU_CAP_MIB, own, f"<= {GPU_CAP_MIB} MiB",
                   note="this process, nvidia-smi per-process samples every 250 steps")  # fmt: skip


spike = Run("closed_loop", vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit
ctl.overlay()


def the_room(sp: Run) -> SimpleNamespace:
    """Walls, clutter, people, start and route path; the batch room redrawn from its manifest's seeds."""
    import yaml

    from sim.scenes import people as pp
    from sim.scenes import room, route
    from sim.scenes import variants as V
    from sim.tasks.commands import ideal_path

    if args.room == "people":
        return SimpleNamespace(name="people", walls=room.walls(), clutter=room.CLUTTER, people=pp.PEOPLE,
                               start=room.START, path=route.path(), variant=None,
                               bounds=tuple(room.ROOM))  # fmt: skip
    doc = yaml.safe_load((BATCH_ROOM / "manifest.yaml").read_text())
    e, sec = doc["environment"], doc["parameters"]["seconds"]
    v = V.draw(e["env_id"], e["room_seed"], e["people_seed"], e["condition"], sec)
    same = json.loads(json.dumps(v.record(), default=list)) == json.loads(
        json.dumps(e["variant"], default=list)
    )
    sp.check("batch_room_matches_source", same, BATCH_ROOM.name, "the same room from the seeds")
    path = route.path(V.route(ideal_path(v.start, v.jitter, sec)))
    return SimpleNamespace(name=BATCH_ROOM.name, walls=v.walls, clutter=v.clutter, people=v.people,
                           start=v.start, path=path, variant=v, bounds=v.size)  # fmt: skip


def build(sp: Run, rm) -> SimpleNamespace:
    """The twin, its sensors, the room and its people in one environment."""
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    from sim.randomisation import textures
    from sim.randomisation.conditions import CONDITIONS
    from sim.scenes import people as pp
    from sim.scenes import room
    from sim.scenes import variants as V
    from sim.sensors import range as rng
    from sim.sensors.fisheye import camera_cfg, eye_cameras, read_map
    from sim.tasks.commands import PHYSICS_DT_S
    from sim.tasks.gpu_base import Base
    from sim.twin_import import twin_asset as ta
    from sim.twin_import.swerve import Swerve
    from sim.twin_import.urdf_model import UrdfModel

    doc = read_map()
    cams = eye_cameras(doc)
    swerve = Swerve.from_urdf(ta.URDF)
    usd_path, rows = ta.convert_twin()
    errors = [r["follower"] + ": " + r["error"] for r in rows if "error" in r]
    sp.check("mimic_fix_applied", not errors, errors, [])
    base = f"{{ENV_REGEX_NS}}/Robot/{ta.BASE_LINK}"
    robot = ta.twin_cfg(usd_path, "{ENV_REGEX_NS}/Robot", UrdfModel.read(ta.URDF), swerve.steer_joints,
                        swerve.drive_joints, (rm.start[0], rm.start[1], 0.0))  # fmt: skip
    cam_cfgs = {c.cam_id: camera_cfg(c, f"{base}/{c.cam_id}") for c in cams}
    tracked = pp.targets(len(rm.people))
    sensors = {
        "lidar": rng.ray_caster_cfg(base, rng.lidar_rays(), rng.LIDAR_RANGE_M, room.TARGETS, tracked),
        "sonar": rng.ray_caster_cfg(base, rng.sonar_rays(), rng.SONAR_RANGE_M, room.TARGETS, tracked),
    }
    people = pp.people_cfgs(rm.people)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=PHYSICS_DT_S))
    if rm.variant is None:
        cfg = room.scene_cfg(1, robot, cam_cfgs, sensors, people)
    else:
        cfg = InteractiveSceneCfg(num_envs=1, env_spacing=15.0)
        for name, c in {"robot": robot, **cam_cfgs, **sensors, **people}.items():
            setattr(cfg, name, c)
    scene = InteractiveScene(cfg)
    tex = None
    if rm.variant is not None:
        tex = textures.build()
        dome = sim_utils.DomeLightCfg(intensity=CONDITIONS[rm.variant.condition].dome, color=(0.9, 0.9, 0.9))
        dome.func("/World/dome", dome)
        V.spawn("/World/envs/env_0", rm.variant, str(tex), hide_clutter=False)
    sim.reset()
    rb = scene["robot"]
    names = list(rb.joint_names)
    return SimpleNamespace(
        doc=doc, cams=cams, sim=sim, scene=scene, robot=rb, usd_path=usd_path, textures=tex,
        steer_ids=[names.index(j) for j in swerve.steer_joints],
        drive_ids=[names.index(j) for j in swerve.drive_joints],
        origins=tensor(scene.env_origins).double(), peds=[scene[f"ped_{i}"] for i in range(len(rm.people))],
        base=Base(swerve.xy, swerve.wheel_radius, "cuda:0"),
    )  # fmt: skip


def write_people(b, rm, t: float) -> None:
    from sim.scenes import people as pp

    o = b.origins[0].cpu().numpy()
    for ped, p in zip(b.peds, rm.people, strict=True):
        x, y, h = pp.pose(p, t)
        ped.write_root_pose_to_sim_index(
            root_pose=cuda(
                [[o[0] + x, o[1] + y, o[2] + pp.PED_Z, 0.0, 0.0, math.sin(h / 2), math.cos(h / 2)]]
            )
        )


def step(b, render: bool) -> None:
    from sim.tasks.commands import PHYSICS_DT_S

    b.scene.write_data_to_sim()
    b.sim.step(render=render)
    b.scene.update(PHYSICS_DT_S)


def joints(b):
    data = b.robot.data
    return tensor(data.joint_pos)[:, b.steer_ids].double(), tensor(data.joint_vel)[:, b.drive_ids].double()


def episode(b, rm, c: ctl.Controller, delay_s: float) -> tuple[dict, dict, dict]:
    """One closed-loop episode from the room's start; returns streams, images and stage seconds."""
    import numpy as np
    import torch

    from flybrain.readout import hmc
    from sim.scenes import people as pp
    from sim.scenes import route
    from sim.sensors import range as rng
    from sim.tasks import gpu_base as gb
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S, CommandDelay

    n_ctrl = round(args.seconds / CONTROL_PERIOD_S)
    n_sub = round(CONTROL_PERIOD_S / PHYSICS_DT_S)
    static = safety.obstacles(rm.walls, rm.clutter)
    carrot, delay = route.Carrot(rm.path), CommandDelay(delay_s)
    pose, twist = cuda([rm.start], torch.float64), torch.zeros(1, 3, device="cuda:0", dtype=torch.float64)
    zero4 = torch.zeros(1, 4, device="cuda:0")
    b.robot.write_joint_position_to_sim_index(position=zero4, joint_ids=b.steer_ids)
    b.robot.write_joint_velocity_to_sim_index(velocity=zero4, joint_ids=b.drive_ids)
    targets = b.robot.actuators.target_command
    targets.set_position_index(value=zero4, joint_ids=b.steer_ids)
    targets.set_velocity_index(value=zero4, joint_ids=b.drive_ids)

    def place(pose, twist):
        b.robot.write_root_pose_to_sim_index(root_pose=gb.root_pose(pose, b.origins).float())
        b.robot.write_root_velocity_to_sim_index(root_velocity=gb.root_velocity(pose, twist).float())

    place(pose, twist)
    write_people(b, rm, 0.0)
    step(b, render=True)  # the sensors see the episode's first poses
    cmd, held = np.zeros(3), None
    rec, images = {}, {cam.cam_id: [] for cam in b.cams}
    sec = dict.fromkeys(ctl.STAGES, 0.0)
    pose_err = 0.0
    torch.cuda.synchronize()
    t_loop = time.perf_counter()
    for k in range(n_ctrl):
        t = k * CONTROL_PERIOD_S
        t0 = time.perf_counter()
        rgb = [tensor(b.scene[cam.cam_id].data.output["rgb"])[0, ..., :3] for cam in b.cams]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        scan = rng.ranges(b.scene["lidar"]).reshape(len(rng.LIDARS), rng.N_LIDAR).astype(np.float32)
        son = rng.ranges(b.scene["sonar"]).reshape(len(rng.SONARS), rng.N_SONAR_RAYS).min(axis=1)
        rp = tensor(b.robot.data.root_pose_w).double()
        odom = np.array([*(rp[0, :2] - b.origins[0, :2]).cpu().numpy(), gb.yaw(rp[:, 3:7]).item()])
        ahead = gb.integrate(pose, twist, PHYSICS_DT_S)[0].cpu().numpy()  # physics moved pose by twist
        pose_err = max(pose_err, float(np.abs(odom[:2] - ahead[:2]).max()),
                       abs(math.remainder(odom[2] - ahead[2], 2 * math.pi)))  # fmt: skip
        goal_xy, phi, d, progress, arrived = carrot.step(odom)
        f_c = route.goal_features(phi, d)
        out = c.step(rgb, f_c, twist[0].cpu().numpy())
        t3 = time.perf_counter()
        cmd = hmc.smooth(cmd, hmc.hm_c(out["cmd"]), CONTROL_PERIOD_S)
        delay.send(t, cmd)
        steer, wheel = joints(b)
        for i in range(n_sub):
            now = delay.arrived(t + i * PHYSICS_DT_S)
            now_s, now_w = joints(b)
            if now is not None and now is not held:
                held = now
                steer_t, wheel_t = b.base.inverse(cuda([held], torch.float64), now_s)
                targets.set_position_index(value=steer_t.float(), joint_ids=b.steer_ids)
                targets.set_velocity_index(value=wheel_t.float(), joint_ids=b.drive_ids)
            twist = b.base.forward(now_s, now_w)
            pose = gb.integrate(pose, twist, PHYSICS_DT_S)
            place(pose, twist)
            if i == n_sub - 1:  # the rendering physics step counts as render, not base
                write_people(b, rm, t + CONTROL_PERIOD_S)
                torch.cuda.synchronize()
                tr = time.perf_counter()
            step(b, render=i == n_sub - 1)
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        people = np.array([pp.pose(p, t) for p in rm.people]).reshape(-1, 3)
        fields = safety.field_events(rng.hits(scan))
        xy = people[:, :2] if len(people) else np.array([[1e3, 1e3]])
        d_static, d_people = safety.clearance(odom, xy, pp.PED_R, static)
        row = {
            "t": t, "odom_pose": odom, "twist_fk": twist[0].cpu().numpy(), "steer": steer[0].cpu().numpy(),
            "wheel_rate": wheel[0].cpu().numpy(), "scan": scan, "sonar": son.astype(np.float32),
            "u_goal": out["u_goal"], "readout": out["readout"], "cmd_raw": out["raw"], "cmd_sat": out["cmd"],
            "cmd": cmd, "cmd_applied": np.zeros(3) if held is None else held, "dn_hz": out["dn_hz"],
            "columns": out["columns"], "people_pose": people.astype(np.float32), "carrot": goal_xy,
            "goal_phi": phi, "goal_d": d, "goal_f": f_c, "progress": progress, "arrived": arrived,
            "l0_protective": fields["protective"], "l0_warning": fields["warning"],
            "clearance_static": d_static, "clearance_people": d_people,
            "contact": min(d_static, d_people) <= 0,
        }  # fmt: skip
        for key, val in row.items():
            rec.setdefault(key, []).append(val)
        for cam, x in zip(b.cams, rgb, strict=True):
            images[cam.cam_id].append(x.cpu().numpy())
        if k % 250 == 0:
            spike.sample_own()
        ctl.tally(sec, out["times"], time.perf_counter() - t0, (t1 - t0) + (t4 - tr), tr - t3)
        if row["contact"]:
            break
    torch.cuda.synchronize()
    sec["wall"] = time.perf_counter() - t_loop
    sec["pose_err"] = pose_err
    arr = {k: np.asarray(v) for k, v in rec.items()}
    return arr, {k: np.stack(v) for k, v in images.items()}, sec


def save(sp: Run, b, rm, bundle, name: str, arm: str, cond: str, arr: dict, images: dict, sec: dict) -> dict:
    """Episode files and manifest; returns the episode's summary metrics."""
    import numpy as np
    import yaml

    from flybrain.connectome.sources import sha256_file
    from flybrain.provenance.run_card import git_state
    from flybrain.readout import hmc
    from sim.sensors import range as rng
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S

    out = sp.out_dir / name
    out.mkdir()
    for cid, im in images.items():
        np.savez_compressed(out / f"cam_{cid}.npz", images=im, t=arr["t"])
    np.savez_compressed(
        out / "streams.npz", **arr, route=rm.path,
        people_names=np.array([p.name for p in rm.people], dtype=str),
        floor_rects=np.array([[c[0], c[1], s[0], s[1]] for c, s in rm.walls]),
        clutter=np.array([[x, y, s[0], s[-1], k == "box"] for k, x, y, s, _, _ in rm.clutter]).reshape(-1, 5),
        room_bounds=np.array(rm.bounds), field_protective=safety.FIELDS["protective"],
        field_warning=safety.FIELDS["warning"], outline=safety.OUTLINE, lidar_azimuth=rng.lidar_azimuth(),
    )  # fmt: skip
    metrics = ctl.summary(arr, sec, bundle.arms[arm][0])
    sha, dirty = git_state()
    manifest = {
        "run": sp.run_id, "episode": name, "arm": arm, "condition": cond, "room": rm.name,
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "status": SMOKE,
        "sources": {"input_map": b.doc["id"], "input_map_calibration_sha256": b.doc["calibration_sha256"],
                    "bundle": bundle.path.name, "bundle_files": bundle.doc["files"], "twin_usd": b.usd_path,
                    "textures": None if b.textures is None else b.textures.name,
                    "git_sha": sha, "git_dirty": dirty},
        "parameters": {"control_period_s": CONTROL_PERIOD_S, "physics_dt_s": PHYSICS_DT_S,
                       "seconds": args.seconds, "kappa_c_m": hmc.KAPPA_C, "v_cap_mps": hmc.V_CAP,
                       "tau_cmd_s": hmc.TAU_CMD, "cmd_delay_s": bundle.cfg.cmd_delay_s,
                       "lost_camera": bundle.cfg.conditions[cond], "g_fe": bundle.g_fe,
                       "flyvis_device": args.flyvis_device,
                       "instance": bundle.arms[arm][0], "readout": bundle.arms[arm][1],
                       "l0": {"fields_placeholder": safety.FIELDS, "ends_on": "contact"},
                       "readout_labels": bundle.doc.get("labels"),
                       "rate_limit": "not applied: a_max, alpha_max unregistered (declared deviation)"},
        "metrics": metrics, "control_steps": len(arr["t"]),
        "files": {p.name: sha256_file(p) for p in sorted(out.glob("*.npz"))},
    }  # fmt: skip
    plain = json.loads(json.dumps(manifest, default=lambda v: v.tolist()))
    (out / "manifest.yaml").write_text(yaml.safe_dump(plain, sort_keys=False), encoding="utf-8")
    return metrics


def body(sp: Run) -> None:
    import numpy as np
    import torch

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd
    from flybrain.interfaces import input_map as im

    cfg = ctl.load_config(CONFIG)
    rm = the_room(sp)
    b = build(sp, rm)
    t0 = time.time()
    m = im.load(REPO / cfg.input_map, expect_anatomy=cfg.input_map_anatomy,
                expect_calibration=cfg.input_map_calibration)  # fmt: skip
    fe = FlyvisFrontEnd.load(args.flyvis_device)
    fronts = {c: ctl.FrontEnd(m, fe, cfg.conditions[c], "cuda:0") for c in args.conditions}
    bundle = ctl.Bundle(REPO / args.bundle, cfg, fronts[args.conditions[0]])
    sp.metric("controller_load_s", round(time.time() - t0, 2))
    sp.metric("bundle", bundle.path.name)

    from sim.tasks.commands import CONTROL_PERIOD_S

    assert ctl.FRAME_S == CONTROL_PERIOD_S, "controller frame must equal the control period"
    n_full = round(args.seconds / CONTROL_PERIOD_S)  # same count as run_episode's n_ctrl
    results = {}
    for arm in args.arms:
        for cond in args.conditions:
            name = f"{'people' if rm.variant is None else 'batch'}-{arm}-{cond}"
            t0 = time.time()
            c = ctl.Controller(bundle, fronts[cond], arm, n_full)
            setup = time.time() - t0
            arr, images, sec = episode(b, rm, c, cfg.cmd_delay_s)
            results[name] = save(sp, b, rm, bundle, name, arm, cond, arr, images, sec) | {"setup_s": setup}
            r = results[name]
            print(f"[closed_loop] {name}: {r['control_steps']} steps, progress {r['route_progress_m']:.2f} m,"
                  f" contact {r['contact']}, share {np.round(r['readout_share'], 3).tolist()}, "
                  f"{r['loop_s_per_step']:.3f} s/step", flush=True)  # fmt: skip
            del c
            torch.cuda.empty_cache()
    sp.metric("episodes", results)
    sp.metric("torch_peak_allocated_gb", round(torch.cuda.max_memory_allocated() / 1e9, 3))
    full = {k: (r["control_steps"] == n_full) or r["contact"] for k, r in results.items()}
    sp.check("every_episode_ran", all(full.values()), full, "full length, or ended by a contact")
    err = max(r["pose_err"] for r in results.values())
    sp.check("base_pose_follows_writes", err <= 1e-4, err, "<= 1e-4 m or rad")


if __name__ == "__main__":  # importable (sim/tasks/dagger.py imported it until sprint 30a)
    run_guarded(spike, body)
