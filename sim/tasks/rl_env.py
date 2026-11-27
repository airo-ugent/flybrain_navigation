"""T1 in the batched twin as a vectorised environment for residual policies (docs/06 2.1 ppo_gru; docs/05 5.2,
6.4, 6.6, 6.7). Isaac Lab, headless, GPU 0; the caller starts the app (baselines/ppo_gru/train.py).

N environments in one scene, each a room of a recorded twin batch redrawn from its seeds (checked against the
episode's manifest) with its walkers and the batch condition's lights and textures: a T1 batch's rooms as
sim/tasks/closed_loop_batch.t1_rooms draws them, each route the planner's path from its start to its goal
(sim/scenes/route.of_room), or a loop-room batch's (its scripted drive's route; PI decision 26 stops new
ones). One step is one 20 ms control period, the loop of sim/tasks/t1_batch.py and closed_loop.py for all
environments at once: the residual is added to u_goal (the bundle's linear law on f_c), saturated (HM-c),
smoothed (tau_cmd 40 ms) and delayed by whole control periods; four 5 ms physics steps move the kinematic base
on the GPU and the people (a T1 room's yield to the robot under the teacher's rule, PI decision 44: each
room's crowd, closed_loop_batch.crowds, steps 20 ms against the base pose the period's observation read, as
sim/tasks/t1_batch.py steps it, and is placed for the next observation; a loop room's people walk their
scripted paths); then the eyes are read, the carrot, the L0 fields and the clearances computed, and the frame
goes through the front end (luminance, the frozen sampler, adaptation, one flyvis step for all 2N eyes on the
CPU, the VPN operator; the controller's pieces).

Observation (docs/05 6.6; baselines/common.observation): the sensor (``lum``: normalised column luminance,
the GRU arm; ``fv``: pooled flyvis outputs; ``vpn``: the VPN currents, an extra control), minus the grey
frame's, then f_c and the measured twist; never the carrot or the route beyond f_c. It is held one control
period, as the core's input in the closed loop (controller.py's hold rule): the residual at step k reads the
frame rendered at the end of step k - 2, the one the core would read, with that period's f_c and twist; zero
at an episode's first step. u_goal is the law on the current f_c, as in the loop. Critic state (privileged,
training only): u_goal, both clearances, progress and time fractions, the applied command. Reward: the
stand-in weights of the config (progress along the route, clearance under a margin, the L0
protective-field event, contact, smoothness of the saturated command). The clearance and contact terms are
the simulator's true clearances (true pose against the true people and statics), a training signal only,
never observed by the actor; progress uses the harness pose the robot has (docs/05 5.2). An episode ends at
contact or arrival (terminated) or at the time limit (truncated); the environment then resets itself, and an
episode's first frame is the grey frame (flyvis at its grey steady state, sensor zero).

Debt: t1_batch.py and closed_loop.py start the app when imported, so the scene build and the physics step are
repeated here, not imported. Smoke, not a result.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from baselines.common import N_GOAL, observation, sectors, sensor
from sim.tasks import controller as ctl

SPACING = 15.0  # m between environment origins of the loop rooms (T1 rooms: sim.scenes.t1.SPACING)
CLEAR_CAP_M = 3.0  # clearances in the critic state are capped here
N_PRIV = 9


def rooms(batch: Path, n: int) -> tuple[list, float]:
    """The first n rooms of a twin batch redrawn from their seeds (checked against each manifest); seconds.
    A T1 batch (its manifests name an episode seed) through closed_loop_batch.t1_rooms."""
    from sim.scenes.variants import draw

    doc = yaml.safe_load((batch / "batch.yaml").read_text())
    first = yaml.safe_load((batch / doc["episodes"][0] / "manifest.yaml").read_text())["environment"]
    if "episode_seed" in first:
        from sim.tasks.closed_loop_batch import t1_rooms

        return t1_rooms(batch, range(n)), float(doc["parameters"]["seconds"])
    out = []
    for name in doc["episodes"][:n]:
        e = yaml.safe_load((batch / name / "manifest.yaml").read_text())["environment"]
        v = draw(e["env_id"], e["room_seed"], e["people_seed"], e["condition"], doc["parameters"]["seconds"])
        if json.loads(json.dumps(v.record(), default=list)) != json.loads(
            json.dumps(e["variant"], default=list)
        ):
            raise ValueError(f"{name}: the room drawn from its seeds differs from its manifest")
        out.append(v)
    if len(out) < n:
        raise ValueError(f"{batch.name} holds {len(out)} rooms, {n} asked")
    return out, float(doc["parameters"]["seconds"])


def route_of(v, seconds: float) -> np.ndarray:
    """The route of v's ideal drive (a loop room's scripted drive)."""
    from sim.scenes import route
    from sim.scenes.variants import route as waypoints
    from sim.tasks.commands import ideal_path

    return route.path(waypoints(ideal_path(v.start, v.jitter, seconds)))


def routes(variants: list, seconds: float) -> list[np.ndarray]:
    """Each room's route: a T1 room's the planner's path from its start to its goal (route.of_room, as the
    batched closed loop's), a loop room's its scripted drive's (route_of)."""
    from sim.scenes import route, t1

    return [route.of_room(v) if isinstance(v, t1.Room) else route_of(v, seconds) for v in variants]


def reward(w: dict, d_progress, clearance, protective, contact, d_cmd) -> dict[str, np.ndarray]:
    """Per-environment reward terms of one step; ``w`` the config's weights (stand-ins, not registered)."""
    near = np.clip(1.0 - np.asarray(clearance) / w["clearance_margin_m"], 0.0, 1.0)
    return {
        "progress": w["progress"] * np.asarray(d_progress),
        "clearance": -w["clearance"] * near,
        "protective": -w["protective"] * np.asarray(protective, float),
        "contact": -w["contact"] * np.asarray(contact, float),
        "smoothness": -w["smoothness"] * (np.asarray(d_cmd) ** 2).sum(-1),
    }


def privileged(u_goal, clear_static, clear_people, s_frac, t_frac, applied) -> np.ndarray:
    """The critic's extra state (N, N_PRIV)."""
    c = np.minimum(np.c_[clear_static, clear_people], CLEAR_CAP_M)
    return np.c_[u_goal, c, s_frac, t_frac, applied].astype(np.float32)


class Hold:
    """The actor's observation held one control period for N environments: each call returns the rows of
    the previous call (zero at the first) and keeps these; ``reset`` puts an episode's first rows."""

    def __init__(self, n: int, width: int):
        self.prev = np.zeros((n, width), np.float32)

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        out, self.prev = self.prev, np.array(rows, np.float32)
        return out

    def reset(self, ids: np.ndarray, rows: np.ndarray) -> None:
        self.prev[ids] = rows


class Delay:
    """The command path's latency in whole control periods for N environments: ``CommandDelay`` resolved to
    steps (what arrives at step k was sent at step k - steps; zero before)."""

    def __init__(self, n: int, steps: int):
        self.q = [np.zeros((n, 3)) for _ in range(steps)]

    def __call__(self, cmd: np.ndarray) -> np.ndarray:
        self.q.append(np.array(cmd, float))
        return self.q.pop(0)

    def reset(self, e: int) -> None:
        for x in self.q:
            x[e] = 0.0


def luminance(rgb):
    """``ctl.luminance`` through one lookup table per channel (a batch's float temporaries stay small)."""
    import torch

    pure = torch.zeros(3, 256, 3, dtype=torch.uint8, device=rgb.device)
    for c in range(3):
        pure[c, :, c] = torch.arange(256, device=rgb.device)
    lut = ctl.luminance(pure)  # (3, 256): channel c's share of the luminance at each level
    return sum(lut[c][rgb[..., c].int()] for c in range(3))


def sample(s: ctl.Sampler, lum):
    """Batched ``ctl.Sampler``: luminance (N, 4, h, w) -> columns (N, 2, 721), uncovered columns grey."""
    import torch

    x = (s.W @ lum.reshape(len(lum), -1).T).T
    return torch.where(s.covered, x, s.grey).reshape(len(lum), *s.shape)


class Eyes:
    """The front end for N environments: sampler and luminance on the GPU, adaptation per environment, one
    flyvis step for all 2N eyes (CPU), the VPN operator; the GRU sensor ``kind`` at ``size``
    (baselines/common.sensor) minus the grey frame's."""

    def __init__(self, m, fe, n: int, device, kind: str, size: str):
        import torch

        from flybrain.interfaces.input_map import FrontEndChain

        self.chain = FrontEndChain(m, fe, 1.0, None)
        self.sampler = ctl.Sampler(self.chain.sampler, device)
        self.fe, self.n, self.kind, self.size = fe, n, kind, size
        d = m.directions()
        self.sec = sectors(d.azimuth_elevation_deg()[0], d.valid)
        with torch.no_grad(), torch.device("cpu"):
            self.state = fe.network.steady_state(1.0, fe.dt, 2 * n, value=0.5)
        self.grey_nodes = self.state.nodes.activity[:2].clone()
        s = self.chain.sampler
        act = self.chain._activity(self.grey_nodes.numpy())[None]
        grey = {
            "columns": np.full((1, *s.covered.shape), s.params.grey),
            "activity": act,
            "currents": self.chain.op(act),
        }
        self.grey = sensor(kind, size, grey, self.sec)  # (1, n_sensor)
        self.n_sensor = self.grey.shape[1]
        self.adapt = [ctl.Adaptation(s.covered, s.params.grey) for _ in range(n)]

    def _sensor(self, cols: np.ndarray, act: np.ndarray) -> np.ndarray:
        cur = self.chain.op(act) if self.kind == "vpn" else None
        frame = {"columns": cols, "activity": act, "currents": cur}
        return (sensor(self.kind, self.size, frame, self.sec) - self.grey).astype(np.float32)

    def reset(self, e: int) -> None:
        s = self.chain.sampler
        self.state.nodes.activity[2 * e : 2 * e + 2] = self.grey_nodes
        self.adapt[e] = ctl.Adaptation(s.covered, s.params.grey)

    def __call__(self, rgb) -> np.ndarray:
        """uint8 images (N, 4, h, w, 3) on the device -> the sensor minus grey (N, n_sensor), float32."""
        import torch

        cols = sample(self.sampler, luminance(rgb)).cpu().numpy().astype(np.float64)
        cols = np.stack([a(c) for a, c in zip(self.adapt, cols, strict=True)])
        x = torch.from_numpy(cols.reshape(2 * self.n, -1).astype(np.float32))[:, None, None, :]
        with torch.no_grad(), torch.device("cpu"):
            self.state = self.fe.network.simulate(x, self.fe.dt, initial_state=self.state, as_states=True)[-1]
        act = self.chain._activity(self.state.nodes.activity.numpy())
        return self._sensor(cols, act.reshape(self.n, 2, *act.shape[1:]))


def tensor(x):
    """An Isaac Lab buffer (ProxyArray or torch tensor) as a torch tensor."""
    return x.torch if hasattr(x, "torch") else x


def build(variants: list, spp: int, scenes=None) -> SimpleNamespace:
    """The twin, its eyes and lidars and the people slots cloned per environment; each room spawned by
    ``scenes`` (sim.scenes.t1 for T1 rooms, at its spacing; else the loop rooms of sim.scenes.variants)."""
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    from sim.randomisation import textures
    from sim.randomisation.conditions import CONDITIONS
    from sim.scenes import people as pp
    from sim.scenes import variants as loop_rooms
    from sim.sensors import range as rng
    from sim.sensors.fisheye import camera_cfg, eye_cameras, read_map
    from sim.tasks.commands import PHYSICS_DT_S
    from sim.tasks.gpu_base import Base
    from sim.twin_import import twin_asset as ta
    from sim.twin_import.swerve import Swerve
    from sim.twin_import.urdf_model import UrdfModel

    V = scenes or loop_rooms
    doc = read_map()
    cams = eye_cameras(doc)
    swerve = Swerve.from_urdf(ta.URDF)
    usd_path, rows = ta.convert_twin()
    if any("error" in r for r in rows):
        raise RuntimeError(f"mimic fix failed: {rows}")
    tex = textures.build()
    base = f"{{ENV_REGEX_NS}}/Robot/{ta.BASE_LINK}"
    slots = [pp.Person(f"slot{i}", ((0, 0), (1, 0)), 1.0, 0.0, 0.0, c) for i, c in enumerate(V.PEOPLE_RGB)]
    statics = ["{ENV_REGEX_NS}/Wall_[^/]*", "{ENV_REGEX_NS}/Clutter_[^/]*"]
    joints = (UrdfModel.read(ta.URDF), swerve.steer_joints, swerve.drive_joints, (0.0, 0.0, 0.0))
    cfg = InteractiveSceneCfg(num_envs=len(variants), env_spacing=V.SPACING if scenes else SPACING)
    cfg.robot = ta.twin_cfg(usd_path, "{ENV_REGEX_NS}/Robot", *joints)
    for c in cams:
        setattr(cfg, c.cam_id, camera_cfg(c, f"{base}/{c.cam_id}", spp))
    cfg.lidar = rng.ray_caster_cfg(base, rng.lidar_rays(), rng.LIDAR_RANGE_M, statics, pp.targets(len(slots)))
    for name, c in pp.people_cfgs(slots).items():
        c.init_state.pos = (0.0, 0.0, -20.0)
        setattr(cfg, name, c)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=PHYSICS_DT_S))
    scene = InteractiveScene(cfg)
    if len({v.condition for v in variants}) != 1:
        raise ValueError("one condition per scene: the dome light is shared")
    dome = sim_utils.DomeLightCfg(intensity=CONDITIONS[variants[0].condition].dome, color=(0.9, 0.9, 0.9))
    dome.func("/World/dome", dome)
    for e, v in enumerate(variants):
        V.spawn(f"/World/envs/env_{e}", v, str(tex), hide_clutter=False)
    sim.reset()
    robot = scene["robot"]
    names = list(robot.joint_names)
    origins = tensor(scene.env_origins).double()
    return SimpleNamespace(
        cams=cams,
        sim=sim,
        scene=scene,
        robot=robot,
        usd_path=usd_path,
        textures=tex.name,
        steer_ids=[names.index(j) for j in swerve.steer_joints],
        drive_ids=[names.index(j) for j in swerve.drive_joints],
        origins=origins,
        origins_np=origins.cpu().numpy(),
        peds=[scene[f"ped_{i}"] for i in range(V.PEOPLE_SLOTS)],
        base=Base(swerve.xy, swerve.wheel_radius, "cuda:0"),
    )


class TwinEnv:
    """N rooms as one vectorised environment: ``reset()`` and ``step(residual)`` return observation dicts
    (x: the held actor rows, priv, u_goal); ``step`` also the reward terms, terminated, truncated and the
    pre-reset observation."""

    def __init__(self, variants, seconds: float, law, eyes: Eyes, weights: dict, delay_steps: int, spp: int):
        import torch

        from sim.scenes import t1
        from sim.tasks import safety

        self.b = build(variants, spp, t1 if isinstance(variants[0], t1.Room) else None)
        self.v, self.n, self.seconds = variants, len(variants), seconds
        self.law, self.eyes, self.w = law, eyes, weights
        self.routes = routes(variants, seconds)
        self.length = np.array([np.hypot(*np.diff(r, axis=0).T).sum() for r in self.routes])
        self.static = [safety.obstacles(v.walls, v.clutter) for v in variants]
        self.start = torch.tensor([v.start for v in variants], device="cuda:0", dtype=torch.float64)
        self.delay = Delay(self.n, delay_steps)
        self.crowds = [None] * self.n if isinstance(variants[0], t1.Room) else None  # a T1 room's people
        self.sec = dict.fromkeys(("render", "physics", "front", "geometry"), 0.0)

    # -- simulator pieces ---------------------------------------------------------------------------------

    def _people(self, t: np.ndarray) -> np.ndarray:
        """Each environment's people (a T1 room's where its crowd stands, a loop room's on their scripted
        paths at its own time t (N,)): poses (N, slots, 3) in the room; written to the simulator, unused slots
        20 m below the floor."""
        from sim.scenes import people as pp

        b = self.b
        xyh = np.full((self.n, len(b.peds), 3), np.nan)
        pos = np.zeros((len(b.peds), self.n, 7))
        pos[..., 2], pos[..., 6] = -20.0, 1.0
        for e, v in enumerate(self.v):
            rows = self.crowds[e].pose if self.crowds else [pp.pose(p, t[e]) for p in v.people]
            for i, row in enumerate(rows):
                xyh[e, i] = x, y, h = row
                pos[i, e] = (x, y, pp.PED_Z, 0.0, 0.0, math.sin(h / 2), math.cos(h / 2))
        pos[..., :3] += b.origins_np[None]
        for ped, rows in zip(b.peds, pos, strict=True):
            ped.write_root_pose_to_sim_index(root_pose=self._cuda(rows))
        return xyh

    @staticmethod
    def _cuda(x, dtype=None):
        import torch

        return torch.as_tensor(x, device="cuda:0", dtype=dtype or torch.float32)

    def _physics(self, render: bool) -> None:
        from sim.tasks.commands import PHYSICS_DT_S

        self.b.scene.write_data_to_sim()
        self.b.sim.step(render=render)
        self.b.scene.update(PHYSICS_DT_S)

    def _place(self) -> None:
        from sim.tasks import gpu_base as gb

        r = self.b.robot
        r.write_root_pose_to_sim_index(root_pose=gb.root_pose(self.pose, self.b.origins).float())
        r.write_root_velocity_to_sim_index(root_velocity=gb.root_velocity(self.pose, self.twist).float())

    def _joints(self):
        d = self.b.robot.data
        steer = tensor(d.joint_pos)[:, self.b.steer_ids]
        return steer.double(), tensor(d.joint_vel)[:, self.b.drive_ids].double()

    def _zero_joints(self, ids: np.ndarray) -> None:
        import torch

        r, z = self.b.robot, torch.zeros(len(ids), 4, device="cuda:0")
        env = self._cuda(ids, torch.int64)
        r.write_joint_position_to_sim_index(position=z, joint_ids=self.b.steer_ids, env_ids=env)
        r.write_joint_velocity_to_sim_index(velocity=z, joint_ids=self.b.drive_ids, env_ids=env)

    # -- episode state ------------------------------------------------------------------------------------

    def _start(self, ids: np.ndarray) -> None:
        """Environments ``ids`` back to the start: pose, twist, commands, delay, front end, carrot, clock and
        a T1 room's people."""
        import torch

        from sim.scenes import route
        from sim.tasks.closed_loop_batch import crowds

        rows = torch.as_tensor(ids, device="cuda:0")
        self.pose[rows], self.twist[rows] = self.start[rows], 0.0
        for e in ids:
            self.t[e], self.cmd[e], self.sat[e], self.applied[e] = 0.0, 0.0, 0.0, 0.0
            self.delay.reset(e)
            self.eyes.reset(e)
            self.carrot[e] = route.Carrot(self.routes[e])
            if self.crowds:
                self.crowds[e] = crowds([self.v[e]])[0]
        self._zero_joints(ids)

    def _geometry(self, ids, people_xyh, scan) -> dict:
        """Carrot, f_c, progress, arrival, clearances and the protective field for environments ``ids``."""
        from sim.scenes import people as pp
        from sim.scenes import route
        from sim.sensors import range as rng
        from sim.tasks import safety

        pose = self.pose.cpu().numpy()
        out = {k: [] for k in ("carrot", "f_c", "s", "arrived", "clear_static", "clear_people", "protective")}
        for e in ids:
            xy, phi, d, s, arrived = self.carrot[e].step(pose[e])
            ppl = people_xyh[e, : len(self.v[e].people), :2]
            cs, cp = safety.clearance(
                pose[e], ppl if len(ppl) else np.array([[1e3, 1e3]]), pp.PED_R, self.static[e]
            )
            prot = scan is not None and safety.field_events(rng.hits(scan[e]))["protective"]
            for k, x in zip(out, (xy, route.goal_features(phi, d), s, arrived, cs, cp, prot), strict=True):
                out[k].append(x)
        return {k: np.asarray(x) for k, x in out.items()}

    def _row(self, sens, g: dict, ids) -> np.ndarray:
        """This period's actor rows (before the hold): sensor, f_c and the measured twist."""
        return observation(sens, g["f_c"], self.twist[ids].cpu().numpy())

    def _obs(self, x, g: dict, ids) -> dict:
        from flybrain.readout.goal import linear_law

        u_goal = linear_law(self.law, g["f_c"])
        priv = privileged(
            u_goal,
            g["clear_static"],
            g["clear_people"],
            g["s"] / self.length[ids],
            self.t[ids] / self.seconds,
            self.applied[ids],
        )
        return {"x": x, "priv": priv, "u_goal": u_goal}

    def reset(self) -> dict:
        """Every environment at its start; the first observation (grey frame)."""
        import torch

        n, ids = self.n, np.arange(self.n)
        self.pose = self.start.clone()
        self.twist = torch.zeros_like(self.pose)
        self.t, self.cmd, self.sat = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 2))
        self.applied, self.carrot = np.zeros((n, 3)), [None] * n
        self._start(ids)
        self._place()
        xyh = self._people(self.t)
        self._physics(render=True)
        g = self._geometry(ids, xyh, None)
        self.hold = Hold(n, self.eyes.n_sensor + N_GOAL)
        self.obs = self._obs(self.hold(self._row(np.zeros((n, self.eyes.n_sensor)), g, ids)), g, ids)
        self.s = g["s"]
        return self.obs

    def step(self, residual: np.ndarray) -> dict:
        """One control period for every environment, the residual (N, 2) (v_x m/s, omega rad/s) on u_goal."""
        import torch

        from flybrain.readout import hmc
        from sim.sensors import range as rng
        from sim.tasks import gpu_base as gb
        from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S

        sat = hmc.saturate(self.obs["u_goal"] + residual)
        d_cmd, self.sat = sat - self.sat, sat
        self.cmd = hmc.smooth(self.cmd, hmc.hm_c(sat), CONTROL_PERIOD_S)
        self.applied = self.delay(self.cmd)
        if self.crowds:  # the people's next poses, against the base pose this period's observation read
            for c, p in zip(self.crowds, self.pose.cpu().numpy(), strict=True):
                c.step(p)
        targets = self.b.robot.actuators.target_command
        n_sub = round(CONTROL_PERIOD_S / PHYSICS_DT_S)
        t0 = time.perf_counter()
        for i in range(n_sub):
            steer, wheel = self._joints()
            if i == 0:
                steer_t, wheel_t = self.b.base.inverse(self._cuda(self.applied, torch.float64), steer)
                targets.set_position_index(value=steer_t.float(), joint_ids=self.b.steer_ids)
                targets.set_velocity_index(value=wheel_t.float(), joint_ids=self.b.drive_ids)
            self.twist = self.b.base.forward(steer, wheel)
            self.pose = gb.integrate(self.pose, self.twist, PHYSICS_DT_S)
            self._place()
            if i == n_sub - 1:
                xyh = self._people(self.t + CONTROL_PERIOD_S)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
            self._physics(render=i == n_sub - 1)
        self.t += CONTROL_PERIOD_S
        rgb = torch.stack(
            [tensor(self.b.scene[c.cam_id].data.output["rgb"])[..., :3] for c in self.b.cams], 1
        )
        scan = (
            rng.ranges(self.b.scene["lidar"]).reshape(self.n, len(rng.LIDARS), rng.N_LIDAR).astype(np.float32)
        )
        t2 = time.perf_counter()
        ids = np.arange(self.n)
        g = self._geometry(ids, xyh, scan)
        clearance = np.minimum(g["clear_static"], g["clear_people"])
        d_progress, contact = g["s"] - self.s, clearance <= 0.0
        terms = reward(self.w, d_progress, clearance, g["protective"], contact, d_cmd)
        term = contact | g["arrived"]
        trunc = (self.t >= self.seconds - 1e-9) & ~term
        t3 = time.perf_counter()
        sens = self.eyes(rgb)
        t4 = time.perf_counter()
        final = self._obs(self.hold(self._row(sens, g, ids)), g, ids)
        info = {
            "terms": terms,
            "progress": g["s"].copy(),
            "d_progress": d_progress,
            "pose": self.pose.cpu().numpy(),
            "carrot": g["carrot"],
            "f_c": g["f_c"],
            "clearance": np.c_[g["clear_static"], g["clear_people"]],
            "protective": g["protective"],
            "contact": contact,
            "arrived": g["arrived"],
            "people": xyh,
            "scan": scan,
            "sat": sat.copy(),
            "applied": self.applied.copy(),
            "t": self.t.copy(),
            "rgb": rgb,
        }
        self.s = g["s"].copy()  # info["progress"] must not see the reset below
        done = np.flatnonzero(term | trunc)
        obs = {k: v.copy() for k, v in final.items()}
        if len(done):
            self._start(done)
            g0 = self._geometry(done, self._people(self.t), None)
            self.hold.reset(done, self._row(np.zeros((len(done), self.eyes.n_sensor)), g0, done))
            o0 = self._obs(np.zeros((len(done), self.eyes.n_sensor + N_GOAL), np.float32), g0, done)
            for k in obs:
                obs[k][done] = o0[k]
            self.s[done] = g0["s"]
        self.obs = obs
        self.sec["physics"] += t1 - t0
        self.sec["render"] += t2 - t1
        self.sec["geometry"] += t3 - t2 + time.perf_counter() - t4
        self.sec["front"] += t4 - t3
        return {
            "obs": obs,
            "final": final,
            "reward": sum(terms.values()),
            "terminated": term,
            "truncated": trunc,
            "info": info,
        }
