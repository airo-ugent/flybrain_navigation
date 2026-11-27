"""T1 twin episode: the twin in the room with walking people, scripted HM-c commands, every sensor recorded.

Isaac Lab environment, one environment, headless. Per control period (20 ms, docs/05 section 1.2) it
reads the four fisheyes (240 x 150, OpenCV fisheye from the frozen input map), both ray-cast
nanoScan3 scans, the eight sonars and the base pose; logs L0 (field events from the scans, clearance
and contact from the geometry, sim/tasks/safety.py) and the carrot's goal features (sim/scenes/route.py);
takes the scripted (v_x, omega) of sim/tasks/commands.py through HM-c, saturation (0.4 m/s) and
smoothing (tau_cmd 40 ms) and sends it down the command path (delay --cmd_delay_s, default 0); then
runs four 5 ms physics steps: the base sets steer and drive targets from the swerve inverse kinematics
when a command arrives, the kinematic base moves by the swerve forward kinematics of the measured steer
angles and wheel rates, and the people (sim/scenes/people.py) move along their paths. A contact ends
the episode.

Output: data/derived/twin_episodes/<run>/ with cam_C01.npz .. cam_C04.npz (images, t), streams.npz
(STREAMS below, the route, the field polygons, and the scene facts the teacher reads: lidar_origin
(scanner xy in base_link), floor_rects (cx, cy, sx, sy) and floor_bounds of the floor plan),
manifest.yaml (sources, parameters, file SHA-256) and result.json (checks, metrics, GPU memory). Log
and draw it with ``uv run --frozen python -m sim.tasks.log_episode data/derived/twin_episodes/<run>``.

Run (licence accepted):
    export OMNI_KIT_ACCEPT_EULA=YES
    scripts/polite_run.sh -c 8 -m 32G -g 0 -- timeout 900 ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python \
        sim/tasks/t1_episode.py

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sim.spike._common import GpuMonitor, Spike, preflight, run_guarded, start_app, to_numpy  # noqa: E402

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

EPISODES = REPO / "data" / "derived" / "twin_episodes"
MAP_ID = "68d9cf1e77830221"
MAP_CALIBRATION_SHA256 = "c1d0ea745698e99d0c9709e8953d790bdd397d5b7f289ef375b8995536bb3bc2"
GPU_CAP_MIB = 10 * 1024  # this task's peak limit (shared card)

parser = argparse.ArgumentParser(description="T1 twin episode with people")
parser.add_argument("--seconds", type=float, default=60.0, help="episode length (s); shorter for a smoke run")
parser.add_argument("--cmd_delay_s", type=float, default=0.0, help="command path delay (s), docs/05 1.3")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True


# recorded per control step, in the order of streams.npz (the first twelve as in 20261007T172536Z)
STREAMS = (
    "t", "cmd_raw", "cmd", "label", "steer_target", "wheel_target",
    "steer", "wheel_rate", "odom_pose", "twist_fk", "scan", "sonar",
    "cmd_applied", "people_pose", "carrot", "goal_phi", "goal_d", "goal_f", "progress", "arrived",
    "l0_protective", "l0_warning", "clearance_static", "clearance_people", "contact",
)  # fmt: skip


class Episode(Spike):
    """A Spike whose files go to data/derived/twin_episodes/<run>/ and whose GPU cap is 10 GB."""

    def __post_init__(self) -> None:
        self.out_dir = EPISODES / self.run_id
        self.out_dir.mkdir(parents=True, exist_ok=False)
        self.monitor = GpuMonitor().start()

    def gpu_checks(self) -> None:
        super().gpu_checks()
        own = self.metrics["gpu_memory"].get("growth_mib", {}).get(self.gpu)
        self.check(
            "gpu_growth_under_10GB", own is not None and own <= GPU_CAP_MIB, own, f"<= {GPU_CAP_MIB} MiB"
        )


spike = Episode("twin_episode", vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit


@dataclass
class Twin:
    """The built scene, and the base and joint access the loop needs (environment 0)."""

    doc: dict  # the input map
    cams: list  # EyeCamera, C01 to C04
    swerve: Any
    usd_path: str
    sim: Any
    scene: Any
    robot: Any
    steer_ids: list[int]
    drive_ids: list[int]
    origin: Any  # env_0 origin in the world
    peds: list  # RigidObject per person

    def write_people(self, t: float) -> None:
        """Place every person at its path pose at time t."""
        from sim.scenes import people as pp

        for ped, (x, y, heading) in zip(self.peds, pp.poses(t), strict=True):
            o, half = self.origin, heading / 2
            ped.write_root_pose_to_sim_index(
                root_pose=cuda(
                    [[o[0] + x, o[1] + y, o[2] + pp.PED_Z, 0.0, 0.0, math.sin(half), math.cos(half)]]
                )
            )

    def write_pose(self, p, twist) -> None:
        """Place the base at planar pose p (x, y, yaw) with body twist (v_x, v_y, omega)."""
        o, half = self.origin, p[2] / 2
        root = [o[0] + p[0], o[1] + p[1], o[2], 0.0, 0.0, math.sin(half), math.cos(half)]
        self.robot.write_root_pose_to_sim_index(root_pose=cuda([root]))
        c, s = math.cos(p[2]), math.sin(p[2])
        vel = [c * twist[0] - s * twist[1], s * twist[0] + c * twist[1], 0.0, 0.0, 0.0, twist[2]]
        self.robot.write_root_velocity_to_sim_index(root_velocity=cuda([vel]))

    def read_pose(self):
        """Planar pose (x, y, yaw) of the base, and its height above the environment origin."""
        import numpy as np

        rp, o = to_numpy(self.robot.data.root_pose_w)[0], self.origin
        return np.array([rp[0] - o[0], rp[1] - o[1], yaw_of(rp[3:7])]), float(rp[2] - o[2])

    def joints(self):
        """Steer angles and wheel rates, measured."""
        q, qd = to_numpy(self.robot.data.joint_pos)[0], to_numpy(self.robot.data.joint_vel)[0]
        return q[self.steer_ids], qd[self.drive_ids]

    def set_targets(self, steer, wheel) -> None:
        """Steer position and wheel velocity targets of the four modules."""
        targets = self.robot.actuators.target_command
        targets.set_position_index(value=cuda(steer[None]), joint_ids=self.steer_ids)
        targets.set_velocity_index(value=cuda(wheel[None]), joint_ids=self.drive_ids)


def cuda(values):
    """A float32 tensor on the simulation device."""
    import torch

    return torch.tensor(values, device="cuda:0", dtype=torch.float32)


def yaw_of(q) -> float:
    """Yaw of an (x, y, z, w) quaternion."""
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def sha256(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene(sp: Spike) -> Twin:
    """Check the inputs (input map, front faces, mimic fix); build the room with the twin and its sensors."""
    import isaaclab.sim as sim_utils
    import numpy as np
    from isaaclab.scene import InteractiveScene

    from sim.scenes import people as pp
    from sim.scenes import room
    from sim.sensors import range as rng
    from sim.sensors.fisheye import camera_cfg, eye_cameras, read_map
    from sim.tasks.commands import PHYSICS_DT_S
    from sim.twin_import import reference as ref
    from sim.twin_import.swerve import Swerve
    from sim.twin_import.twin_asset import (
        BASE_LINK,
        URDF,
        convert_twin,
        twin_cfg,
    )
    from sim.twin_import.urdf_model import UrdfModel

    doc = read_map()
    sp.check("input_map_id", doc["id"] == MAP_ID, doc["id"], MAP_ID)
    sp.check(
        "input_map_calibration_hash",
        doc["calibration_sha256"] == MAP_CALIBRATION_SHA256,
        doc["calibration_sha256"][:16],
        MAP_CALIBRATION_SHA256[:16],
    )
    cams = eye_cameras(doc)
    face_err = {
        c.cam_id: float(np.abs(np.subtract(c.front_face, ref.FISHEYE_FRONT_FACES[c.cam_id][0])).max())
        for c in cams
    }
    sp.metric("front_face_vs_docs05_m", face_err)
    sp.check(
        "front_faces_within_rounding_of_docs05",
        max(face_err.values()) <= ref.ROUNDING_TOL_M,
        max(face_err.values()),
        f"<= {ref.ROUNDING_TOL_M} m",
    )
    swerve = Swerve.from_urdf(URDF)
    sp.metric("swerve_axes_m", swerve.xy)
    sp.metric("wheel_radius_m", swerve.wheel_radius)
    t0 = time.time()
    usd_path, rows = convert_twin()
    sp.metric("convert_s", round(time.time() - t0, 2))
    errors = [r["follower"] + ": " + r["error"] for r in rows if "error" in r]
    sp.check("mimic_fix_applied", not errors, errors, [])

    base = f"{{ENV_REGEX_NS}}/Robot/{BASE_LINK}"
    robot_cfg = twin_cfg(
        usd_path,
        "{ENV_REGEX_NS}/Robot",
        UrdfModel.read(URDF),
        swerve.steer_joints,
        swerve.drive_joints,
        (room.START[0], room.START[1], 0.0),
    )
    cam_cfgs = {c.cam_id: camera_cfg(c, f"{base}/{c.cam_id}") for c in cams}
    sensor_cfgs = {
        "lidar": rng.ray_caster_cfg(base, rng.lidar_rays(), rng.LIDAR_RANGE_M, room.TARGETS, pp.TARGETS),
        "sonar": rng.ray_caster_cfg(base, rng.sonar_rays(), rng.SONAR_RANGE_M, room.TARGETS, pp.TARGETS),
    }
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=PHYSICS_DT_S))
    scn = InteractiveScene(room.scene_cfg(1, robot_cfg, cam_cfgs, sensor_cfgs, pp.people_cfgs()))
    stage = sim_utils.get_current_stage()
    welds = [str(p.GetPath()) for p in stage.Traverse() if p.GetName() == "root_joint"]
    sp.check("no_root_weld", not welds, welds, [])
    sim.reset()
    robot = scn["robot"]
    names = list(robot.joint_names)
    steer_ids = [names.index(n) for n in swerve.steer_joints]
    drive_ids = [names.index(n) for n in swerve.drive_joints]
    sp.check("articulation_floating_base", not robot.is_fixed_base, robot.is_fixed_base, False)
    sp.metric("articulation_joints", len(names))
    origin = scn.env_origins[0].detach().cpu().numpy()
    peds = [scn[f"ped_{i}"] for i in range(len(pp.PEOPLE))]
    return Twin(doc, cams, swerve, usd_path, sim, scn, robot, steer_ids, drive_ids, origin, peds)


def loop(tw: Twin) -> tuple[dict, dict, dict]:
    """Run the episode; return the streams, the images by camera and the loop's measurements.

    Per control step: read every sensor and the base pose; log L0 and the carrot; take the scripted
    command through HM-c, saturation and smoothing and send it down the command path. Then, through
    the physics steps: the base turns an arrived command into steer and drive targets, the kinematic
    base follows the swerve forward kinematics of the measured joint states, the people walk on.
    A contact ends the episode after its step is recorded.
    """
    import numpy as np
    import torch

    from flybrain.readout import hmc
    from sim.scenes import people as pp
    from sim.scenes import room, route
    from sim.sensors import range as rng
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S, SCRIPT, CommandDelay, command
    from sim.twin_import import swerve as sw

    lidar, sonar = tw.scene["lidar"], tw.scene["sonar"]
    cam_sensors = [tw.scene[c.cam_id] for c in tw.cams]
    n_ctrl = round(args.seconds / CONTROL_PERIOD_S)
    n_sub = round(CONTROL_PERIOD_S / PHYSICS_DT_S)
    labels = [s[4] for s in SCRIPT]
    static = safety.obstacles()
    carrot = route.Carrot(route.path())
    delay = CommandDelay(args.cmd_delay_s)
    pose = np.array(room.START, dtype=float)
    tw.write_pose(pose, np.zeros(3))
    tw.write_people(0.0)
    cmd, twist, held = np.zeros(3), np.zeros(3), None
    steer_t, wheel_t = np.zeros(4), np.zeros(4)
    rec = {k: [] for k in STREAMS}
    images = {c.cam_id: np.zeros((n_ctrl, c.height, c.width, 3), np.uint8) for c in tw.cams}
    pose_err, z_err, t_render, t_ray, t_people, t_physics = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    cam_pose_err = None
    torch.cuda.synchronize()
    t_loop = time.time()
    for k in range(n_ctrl):
        t = k * CONTROL_PERIOD_S
        # observations at t
        t1 = time.time()
        for c, s in zip(tw.cams, cam_sensors, strict=True):
            images[c.cam_id][k] = to_numpy(s.data.output["rgb"])[0, ..., :3]
        t2 = time.time()
        scan = rng.ranges(lidar)[0].reshape(len(rng.LIDARS), rng.N_LIDAR)
        son = rng.ranges(sonar)[0].reshape(len(rng.SONARS), rng.N_SONAR_RAYS).min(axis=1)
        t_render += t2 - t1
        t_ray += time.time() - t2
        odom, z = tw.read_pose()
        ahead = sw.integrate(pose, twist, PHYSICS_DT_S)  # physics moves the written pose by the written twist
        pose_err = max(
            pose_err,
            float(np.abs(odom[:2] - ahead[:2]).max()),
            abs(math.remainder(odom[2] - ahead[2], 2 * math.pi)),
        )
        z_err = max(z_err, abs(z))
        if k == 1:  # the camera follows base_link: optical origin = base pose (+) offset
            ca, sa = math.cos(odom[2]), math.sin(odom[2])
            rot = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            want = np.array([odom[0], odom[1], 0.0]) + tw.origin + rot @ np.array(tw.cams[0].pos)
            cam_pose_err = float(np.abs(to_numpy(cam_sensors[0].data.pos_w)[0] - want).max())
        steer, wheel_rate = tw.joints()
        # L0 and the carrot at t
        people = pp.poses(t)
        fields = safety.field_events(rng.hits(scan))
        d_static, d_people = safety.clearance(odom, people[:, :2], pp.PED_R, static)
        goal_xy, phi, d, progress, arrived = carrot.step(odom)
        # command
        vx, w, label = command(t)
        raw = hmc.hm_c(hmc.saturate((vx, w)))
        cmd = hmc.smooth(cmd, raw, CONTROL_PERIOD_S)
        delay.send(t, cmd)
        # physics: the base takes arrived commands, the kinematic base follows the wheels, people walk
        for i in range(n_sub):
            now = delay.arrived(t + i * PHYSICS_DT_S)
            if now is not None and now is not held:
                held = now
                steer_t, wheel_t = tw.swerve.inverse(held, tw.joints()[0])
                tw.set_targets(steer_t, wheel_t)
            twist = tw.swerve.forward(*tw.joints())
            pose = sw.integrate(pose, twist, PHYSICS_DT_S)
            tw.write_pose(pose, twist)
            t3 = time.time()
            if i == n_sub - 1:  # sensors are read only at control steps: place people for the next one
                tw.write_people(t + CONTROL_PERIOD_S)
            t4 = time.time()
            tw.scene.write_data_to_sim()
            tw.sim.step(render=i == n_sub - 1)
            tw.scene.update(PHYSICS_DT_S)
            t_people += t4 - t3
            t_physics += time.time() - t4
        step = {
            "t": t,
            "cmd_raw": raw,
            "cmd": cmd,
            "label": labels.index(label),
            "steer_target": steer_t,
            "wheel_target": wheel_t,
            "steer": steer,
            "wheel_rate": wheel_rate,
            "odom_pose": odom,
            "twist_fk": twist,
            "scan": scan,
            "sonar": son,
            "cmd_applied": np.zeros(3) if held is None else held,
            "people_pose": people,
            "carrot": goal_xy,
            "goal_phi": phi,
            "goal_d": d,
            "goal_f": route.goal_features(phi, d),
            "progress": progress,
            "arrived": arrived,
            "l0_protective": fields["protective"],
            "l0_warning": fields["warning"],
            "clearance_static": d_static,
            "clearance_people": d_people,
            "contact": min(d_static, d_people) <= 0.0,
        }
        for key, val in step.items():
            rec[key].append(val)
        if step["contact"]:
            break
    torch.cuda.synchronize()
    measured = {
        "wall": time.time() - t_loop,
        "t_render": t_render,
        "t_ray": t_ray,
        "t_people": t_people,
        "t_physics": t_physics,
        "pose_err": pose_err,
        "z_err": z_err,
        "cam_pose_err": cam_pose_err,
    }
    arr = {k: np.asarray(v) for k, v in rec.items()}
    for key in ("scan", "sonar", "people_pose"):
        arr[key] = arr[key].astype(np.float32)
    n = len(arr["t"])
    return arr, {cid: im[:n] for cid, im in images.items()}, measured


def checks(sp: Spike, arr: dict, images: dict, m: dict) -> None:
    """Timing metrics; pose, camera, scan, image and speed checks; tracking metrics."""
    import numpy as np

    from flybrain.readout.hmc import V_CAP
    from sim.tasks.commands import CONTROL_PERIOD_S, SCRIPT

    n_ctrl = len(arr["t"])
    sp.metric("control_steps", n_ctrl)
    sp.metric("loop_wall_s", round(m["wall"], 2))
    sp.metric("control_steps_per_s", round(n_ctrl / m["wall"], 2))
    sp.metric("real_time_factor", round(n_ctrl * CONTROL_PERIOD_S / m["wall"], 3))
    sp.metric("camera_read_s", round(m["t_render"], 2))
    sp.metric("ray_read_s", round(m["t_ray"], 2))
    sp.metric("people_write_s", round(m["t_people"], 2))
    sp.metric("physics_render_s", round(m["t_physics"], 2))
    sp.check("base_pose_follows_writes", m["pose_err"] <= 1e-4, m["pose_err"], "<= 1e-4 m or rad")
    sp.check("base_on_floor", m["z_err"] <= 1e-4, m["z_err"], "<= 1e-4 m")
    cam_err = m["cam_pose_err"]
    sp.check("camera_follows_base_link_1mm", cam_err is not None and cam_err <= 1e-3, cam_err, "<= 0.001 m")

    finite = np.isfinite(arr["scan"]).mean(axis=2)  # (T, 2)
    sp.metric("scan_hit_fraction_min", finite.min(axis=0))
    sp.check(
        "both_scans_nonempty_every_step", bool((finite > 0.5).all()), float(finite.min()), "> 0.5 of rays hit"
    )
    stand = [s[4] for s in SCRIPT].index("stand")
    still = [k for k in range(10, n_ctrl) if arr["label"][k] == stand]
    if len(still) > 1:  # frame-to-frame change of a static scene (renderer noise)
        sp.metric(
            "static_frame_noise_grey",
            {
                cid: float(np.abs(np.diff(im[still].astype(np.int16), axis=0)).mean())
                for cid, im in images.items()
            },
        )
    stds = np.array([im.reshape(len(im), -1).std(axis=1).min() for im in images.values()])
    sp.check("every_image_not_constant", bool((stds > 1.0).all()), stds, "> 1.0 grey levels")
    track = np.abs(arr["twist_fk"] - arr["cmd"])  # same control step
    sp.metric("twist_tracking_abs_err_median", np.median(track, axis=0))
    sp.metric("twist_tracking_abs_err_p95", np.percentile(track, 95, axis=0))
    sp.metric("final_odom_pose", arr["odom_pose"][-1])
    sp.metric("max_speed_mps", float(np.hypot(arr["twist_fk"][:, 0], arr["twist_fk"][:, 1]).max()))
    cmd_speed = float(np.hypot(arr["cmd"][:, 0], arr["cmd"][:, 1]).max())
    sp.check("speed_cap_0p4", cmd_speed <= V_CAP + 1e-9, cmd_speed, f"<= {V_CAP} m/s")


def people_checks(sp: Spike, tw: Twin, arr: dict, images: dict) -> None:
    """Episode length, people in the scans, sonars and eyes, the carrot, L0, the command delay."""
    import numpy as np

    from sim.scenes import people as pp
    from sim.sensors import range as rng
    from sim.tasks.commands import CONTROL_PERIOD_S
    from sim.twin_import.camera_model import FisheyeModel

    n = len(arr["t"])
    want = round(args.seconds / CONTROL_PERIOD_S)
    sp.check("full_length_no_contact", n == want and not arr["contact"].any(), n, want)

    # people in base_link at each step; lidar hits on each capsule's section at the scan plane
    r_scan = pp.scan_radius(rng.LIDARS["S01"][0][2])
    yaw = arr["odom_pose"][:, 2]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    d = arr["people_pose"][..., :2] - arr["odom_pose"][:, None, :2]
    rel = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)  # (T, P, 2)
    seen = np.zeros(rel.shape[:2], bool)
    err = 0.0
    for k in range(n):
        pts = rng.hits(arr["scan"][k])
        for i in range(len(pp.PEOPLE)):
            dist = np.hypot(*(pts - rel[k, i]).T)
            near = dist < r_scan + 0.1
            if near.any():
                seen[k, i] = True
                err = max(err, float(np.abs(dist[near] - r_scan).max()))
    sp.metric("lidar_people_steps_seen", {p.name: int(seen[:, i].sum()) for i, p in enumerate(pp.PEOPLE)})
    sp.check(
        "lidar_tracks_people_1cm", seen.any(axis=0).all() and err <= 0.01, err, "<= 0.01 m on every person"
    )

    # sonar: a reading within 0.15 m of the capsule's surface at the transducer height
    r_sonar = pp.scan_radius(rng.SONARS["front"][0][2])
    echoes = 0
    for j, (xyz, _) in enumerate(rng.SONARS.values()):
        gap = np.hypot(*(rel - np.array(xyz[:2])).transpose(2, 0, 1)).min(axis=1) - r_sonar  # (T,)
        echoes += int(
            ((arr["sonar"][:, j] < rng.SONAR_RANGE_M) & (np.abs(arr["sonar"][:, j] - gap) < 0.15)).sum()
        )
    sp.check("sonar_echoes_people", echoes > 0, echoes, "> 0 sonar readings on a person")

    # eyes: the person's axis at camera height projects onto person-coloured pixels (in lidar sight)
    rgb = np.array([p.rgb for p in pp.PEOPLE])
    hits, tries = {}, {}
    for cam in tw.cams:
        rec = next(
            r for r in tw.doc["components"]["cameras"]["record"]["cameras"] if r["cam_id"] == cam.cam_id
        )
        rot = np.array(rec["R_base_optical"], dtype=float)
        model = FisheyeModel(cam.f, cam.f, cam.cx, cam.cy, cam.k, cam.width, cam.height)
        hits[cam.cam_id] = tries[cam.cam_id] = 0
        for k in range(0, n, 10):
            for i in range(len(pp.PEOPLE)):
                p_opt = rot.T @ (np.array([*rel[k, i], cam.pos[2]]) - np.array(cam.pos))
                if not seen[k, i] or p_opt[2] <= 0.1 or np.linalg.norm(p_opt) > 5.0:
                    continue
                u, v = model.project(p_opt[None])[0].round().astype(int)
                if not (3 <= u < cam.width - 3 and 3 <= v < cam.height - 3):
                    continue
                patch = images[cam.cam_id][k, v - 2 : v + 3, u - 2 : u + 3].reshape(-1, 3).astype(float)
                lo = np.minimum(patch[:, 0], patch[:, 2])
                tries[cam.cam_id] += 1
                hits[cam.cam_id] += int(((patch[:, 1] < 0.6 * lo) & (lo > 40)).mean() >= 0.2)
    sp.metric("eye_people_projections", {cid: [hits[cid], tries[cid]] for cid in hits})
    frac = sum(hits.values()) / max(1, sum(tries.values()))
    sp.check(
        "eyes_see_people", sum(tries.values()) > 0 and frac >= 0.8, round(frac, 3), ">= 0.8 of projections"
    )
    sp.metric("people_colours", rgb)

    # carrot and goal features
    f = arr["goal_f"]
    sp.check(
        "goal_features_well_formed",
        bool((f[:, 2] <= 2.5).all() and np.allclose(f[:, 0] ** 2 + f[:, 1] ** 2, 1.0)),
        float(f[:, 2].max()),
        "d capped at 2.5 m, unit bearing",
    )
    sp.check("route_progress_monotone", bool((np.diff(arr["progress"]) >= 0).all()), None, "non-decreasing")
    sp.metric("route_progress_final_m", float(arr["progress"][-1]))
    sp.metric("arrived_first_t", float(arr["t"][arr["arrived"]][0]) if arr["arrived"].any() else None)

    # L0
    for name in ("protective", "warning"):
        ev = arr[f"l0_{name}"]
        sp.metric(f"l0_{name}_steps", int(ev.sum()))
        sp.metric(f"l0_{name}_first_t", float(arr["t"][ev][0]) if ev.any() else None)
    sp.check(
        "warning_field_covers_protective",
        bool((arr["l0_warning"] | ~arr["l0_protective"]).all()),
        None,
        "every protective event is a warning event",
    )
    sp.metric("clearance_static_min_m", float(arr["clearance_static"].min()))
    sp.metric("clearance_people_min_m", float(arr["clearance_people"].min()))
    sp.metric("contact_steps", int(arr["contact"].sum()))
    first = arr["l0_protective"] | arr["contact"]
    sp.metric("l0_failure_t", float(arr["t"][first][0]) if first.any() else None)

    # command path delay: the base holds the command sent delay steps earlier
    lag = round(args.cmd_delay_s / CONTROL_PERIOD_S)
    if abs(lag * CONTROL_PERIOD_S - args.cmd_delay_s) < 1e-9:
        dev = float(np.abs(arr["cmd_applied"][lag:] - arr["cmd"][: n - lag]).max())
        sp.check(
            "command_delay_steps", dev <= 1e-12 and not arr["cmd_applied"][:lag].any(), dev, f"{lag} steps"
        )


def save(sp: Spike, tw: Twin, arr: dict, images: dict) -> None:
    """Write the camera files, streams.npz and manifest.yaml (sources, parameters, file SHA-256)."""
    import numpy as np
    import yaml

    from flybrain.readout import hmc
    from sim.scenes import people as pp
    from sim.scenes import room, route
    from sim.sensors import range as rng
    from sim.sensors.fisheye import SAMPLES_PER_PIXEL
    from sim.tasks import safety
    from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S, SCRIPT
    from sim.twin_import.twin_asset import URDF

    out = sp.out_dir
    for cid, im in images.items():
        np.savez_compressed(out / f"cam_{cid}.npz", images=im, t=arr["t"])
    np.savez_compressed(
        out / "streams.npz",
        **arr,
        labels=np.array([s[4] for s in SCRIPT]),
        lidar_azimuth=rng.lidar_azimuth(),
        lidar_names=np.array(list(rng.LIDARS)),
        sonar_names=np.array(list(rng.SONARS)),
        people_names=np.array([p.name for p in pp.PEOPLE]),
        route=route.path(),
        lidar_origin=np.array([xyz[:2] for xyz, _ in rng.LIDARS.values()]),
        floor_rects=np.array([[c[0], c[1], s[0], s[1]] for c, s in room.walls()]),
        floor_bounds=np.array([-1, -1, 1, 1]) * (np.tile(room.ROOM, 2) / 2 + 0.5),  # the room plus 0.5 m
        field_protective=safety.FIELDS["protective"],
        field_warning=safety.FIELDS["warning"],
        outline=safety.OUTLINE,
    )
    manifest = {
        "run": sp.run_id,
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "sources": {
            "urdf": str(URDF.relative_to(REPO)),
            "urdf_sha256": sha256(URDF),
            "input_map": MAP_ID,
            "input_map_calibration_sha256": tw.doc["calibration_sha256"],
            "twin_usd": tw.usd_path,
        },
        "parameters": {
            "control_period_s": CONTROL_PERIOD_S,
            "physics_dt_s": PHYSICS_DT_S,
            "seconds": args.seconds,
            "script": [list(s) for s in SCRIPT],
            "kappa_c_m": hmc.KAPPA_C,
            "v_cap_mps": hmc.V_CAP,
            "tau_cmd_s": hmc.TAU_CMD,
            "sonar_half_angle_deg": rng.SONAR_HALF_ANGLE_DEG,
            "sonar_range_m": rng.SONAR_RANGE_M,
            "samples_per_pixel": SAMPLES_PER_PIXEL,
            "lidar_range_m": rng.LIDAR_RANGE_M,
            "room": {"size_m": room.ROOM, "start": room.START, "clutter": [list(c) for c in room.CLUTTER]},
            "people": {
                "radius_m": pp.PED_R,
                "height_m": 2 * pp.PED_R + pp.PED_CYL,
                "walkers": [vars(p) for p in pp.PEOPLE],
            },
            "route": {
                "waypoints": route.WAYPOINTS,
                "carrot_m": route.CARROT_M,
                "d_cap_m": route.D_CAP_M,
                "arrival_m": route.ARRIVAL_M,
                "progress_window_m": route.PROGRESS_WINDOW_M,
            },
            "l0": {
                "footprint_m": safety.FOOTPRINT,
                "fields_placeholder": {k: v.tolist() for k, v in safety.FIELDS.items()},
                "ends_on": "contact",
            },
            "cmd_delay_s": args.cmd_delay_s,
            "cameras": {
                c.cam_id: {"f": c.f, "cx": c.cx, "cy": c.cy, "k": c.k, "pos": c.pos, "quat_xyzw": c.quat_xyzw}
                for c in tw.cams
            },
        },
        "files": {p.name: sha256(p) for p in sorted(out.glob("*.npz"))},
    }
    (out / "manifest.yaml").write_text(
        yaml.safe_dump(json.loads(json.dumps(manifest, default=list)), sort_keys=False), encoding="utf-8"
    )
    sp.metric("episode_dir", str(out))


def body(sp: Spike) -> None:
    tw = scene(sp)
    arr, images, measured = loop(tw)
    checks(sp, arr, images, measured)
    people_checks(sp, tw, arr, images)
    save(sp, tw, arr, images)


run_guarded(spike, body)
