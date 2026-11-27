"""Spike 5: ray-cast lidar and sonar against rigid capsule proxies in 64 parallel environments.

The campaign route for range sensing (docs/06 section 3.2 table, docs/02 section 4): Isaac Lab's
MultiMeshRayCaster on the GPU, pedestrians as kinematic capsules (radius 0.25 m, 1.7 m tall), glass
through per-sensor target lists (lidar passes, sonar reflects). Each environment holds a robot proxy
(the 0.727 x 0.632 m footprint), two planar nanoScan3 patterns at the scanner poses (275 deg at
0.1667 deg = 1,651 rays each, 40 m, scan plane 0.197 m), eight sonar cones at the bumper poses
(z = 0.0385 m; half-angle --sonar_half_angle, default 8 deg [verify: sonar data sheet]), four walls at
5 m, one glass pane and eight capsules.

Measures:
- correctness in every environment: the front-left lidar ray toward a capsule at (1.5, 0) reads
  |p - s| - r through the glass pane at x = 1.0 (lidar passes glass); the front sonar reads the glass
  (0.665 m); after the capsule moves to (2.5, 0) the lidar reads the new distance (rigid-mesh tracking,
  docs/06 section 3.2 [verify]);
- throughput with all capsules moving: environment steps per second and rays per second over
  --steps steps, with physics at 60 Hz and both sensors updated every step;
- GPU memory against the 24 GB limit.

Expected: no platform-simulator figure exists (it used RTX sensors only). Pass: every environment's
three readings within 0.01 m [design]; memory under 24 GB. Throughput is logged, not judged.

Run (licence accepted, GPU approved):
    export OMNI_KIT_ACCEPT_EULA=YES
    scripts/polite_run.sh -g 1 -t spike-s5 -- ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python \
        sim/spike/s5_raycast_64env.py --num_envs 64

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
Isaac Lab APIs checked against the v3.0.0-EA source. [verify] items: the ray caster follows a
kinematic rigid body's pose; capsule targets under {ENV_REGEX_NS} are resolved per environment;
track_mesh_transforms follows poses written with write_root_pose_to_sim_index.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim.spike._common import Spike, preflight, run_guarded, start_app

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Spike 5: ray-cast lidar and sonar, parallel environments")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--sonar_half_angle", type=float, default=8.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

spike = Spike("s5_raycast_64env", vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit

# the base URDF (base_link), docs/02 section 1
LIDARS = [((0.265, 0.2175, 0.197), math.pi / 4), ((-0.265, -0.2175, 0.197), -3 * math.pi / 4)]
SONARS = [
    ((0.3299, 0.0, 0.0385), 0.0),
    ((-0.3299, 0.0, 0.0385), math.pi),
    ((0.0, 0.2825, 0.0385), math.pi / 2),
    ((0.0, -0.2825, 0.0385), -math.pi / 2),
    ((0.304, 0.2565, 0.0385), math.pi / 4),
    ((-0.304, 0.2565, 0.0385), 3 * math.pi / 4),
    ((-0.304, -0.2565, 0.0385), -3 * math.pi / 4),
    ((0.304, -0.2565, 0.0385), -math.pi / 4),
]
LIDAR_FOV = (-137.5, 137.5)
LIDAR_RES = 0.1667
SONAR_RINGS, SONAR_PER_RING = 3, 8  # each sonar cone: the axis and 3 rings of 8 rays
N_PED = 8
PED_R, PED_CYL = 0.25, 1.2  # capsule radius and cylinder length: 1.7 m tall
PED_Z = PED_R + PED_CYL / 2
GLASS_X, GLASS_T = 1.0, 0.01
ROBOT_Z = 0.15  # proxy box centre; sensor offsets bring the ray frame back to base_link
WALLS = "{ENV_REGEX_NS}/Wall_[^/]*"  # roots only: ".*" would also match each wall's geometry children


def lidar_rays(device):
    import torch

    n = math.ceil((LIDAR_FOV[1] - LIDAR_FOV[0]) / LIDAR_RES) + 1
    az = torch.deg2rad(torch.linspace(LIDAR_FOV[0], LIDAR_FOV[1], n))
    starts, dirs = [], []
    for (x, y, z), yaw in LIDARS:
        a = az + yaw
        dirs.append(torch.stack([torch.cos(a), torch.sin(a), torch.zeros_like(a)], dim=-1))
        starts.append(torch.tensor([x, y, z]).repeat(n, 1))
    return torch.cat(starts).to(device), torch.cat(dirs).to(device)


def sonar_rays(device):
    import torch

    half = math.radians(args.sonar_half_angle)
    local = [(0.0, 0.0)]
    for ring in range(1, SONAR_RINGS + 1):
        t = half * ring / SONAR_RINGS
        local += [(t, 2 * math.pi * k / SONAR_PER_RING) for k in range(SONAR_PER_RING)]
    starts, dirs = [], []
    for (x, y, z), yaw in SONARS:
        for t, phi in local:
            d = torch.tensor([math.cos(t), math.sin(t) * math.cos(phi), math.sin(t) * math.sin(phi)])
            c, s = math.cos(yaw), math.sin(yaw)
            dirs.append(torch.tensor([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]]))
            starts.append(torch.tensor([x, y, z]))
    return torch.stack(starts).to(device), torch.stack(dirs).to(device)


def body(sp: Spike) -> None:
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors.ray_caster import MultiMeshRayCaster, MultiMeshRayCasterCfg
    from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
    from isaaclab.utils import configclass

    @configclass
    class LidarPairPatternCfg(PatternBaseCfg):
        func = staticmethod(lambda cfg, device: lidar_rays(device))

    @configclass
    class SonarPatternCfg(PatternBaseCfg):
        func = staticmethod(lambda cfg, device: sonar_rays(device))

    kin = sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)
    target = MultiMeshRayCasterCfg.RaycastTargetCfg

    def ped_targets():
        # One tracked target per capsule. The EA ray caster fullmatches prim_expr against every
        # descendant of the env_0 prototype, so "Ped_.*" also took Ped_i/geometry and
        # Ped_i/geometry/mesh (24 mesh slots per env for 8 bodies), and its PhysX pose view (8 per
        # env) then filled the wrong slots: the capsules never sat where they were placed.
        return [
            target(prim_expr=f"{{ENV_REGEX_NS}}/Ped_{i}", track_mesh_transforms=True) for i in range(N_PED)
        ]

    def wall(name, pos, size):
        return AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=sim_utils.CuboidCfg(size=size),
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        )

    def ped(i):
        return RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Ped_{i}",
            spawn=sim_utils.CapsuleCfg(
                radius=PED_R,
                height=PED_CYL,
                axis="Z",
                rigid_props=kin,
                mass_props=sim_utils.MassPropertiesCfg(mass=70.0),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(3.5 * math.cos(i), 3.5 * math.sin(i), PED_Z)),
        )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
        light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DistantLightCfg(intensity=2000.0))
        robot = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.CuboidCfg(
                size=(0.727, 0.632, 0.3),
                rigid_props=kin,
                mass_props=sim_utils.MassPropertiesCfg(mass=125.0),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, ROBOT_Z)),
        )
        wall_0 = wall("Wall_0", (5.0, 0.0, 1.0), (0.1, 10.0, 2.0))
        wall_1 = wall("Wall_1", (-5.0, 0.0, 1.0), (0.1, 10.0, 2.0))
        wall_2 = wall("Wall_2", (0.0, 5.0, 1.0), (10.0, 0.1, 2.0))
        wall_3 = wall("Wall_3", (0.0, -5.0, 1.0), (10.0, 0.1, 2.0))
        glass = wall("Glass", (GLASS_X, 0.0, 1.0), (GLASS_T, 1.5, 2.0))
        lidar = MultiMeshRayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, -ROBOT_Z)),
            ray_alignment="base",
            max_distance=40.0,
            pattern_cfg=LidarPairPatternCfg(),
            mesh_prim_paths=[*ped_targets(), target(prim_expr=WALLS, track_mesh_transforms=False)],
        )
        sonar = MultiMeshRayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, -ROBOT_Z)),
            ray_alignment="base",
            max_distance=5.0,
            pattern_cfg=SonarPatternCfg(),
            mesh_prim_paths=[
                *ped_targets(),
                target(prim_expr=WALLS, track_mesh_transforms=False),
                target(prim_expr="{ENV_REGEX_NS}/Glass", track_mesh_transforms=False),
            ],
        )
        # eight capsules ped_0 .. ped_7 (class-body namespace; configclass annotates them)
        for _i in range(N_PED):
            locals()[f"ped_{_i}"] = ped(_i)
        del _i

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1 / 60))
    scene = InteractiveScene(SceneCfg(num_envs=args.num_envs, env_spacing=12.0))
    sim.reset()
    dt = sim.get_physics_dt()
    lidar: MultiMeshRayCaster = scene["lidar"]
    sonar: MultiMeshRayCaster = scene["sonar"]
    peds: list[RigidObject] = [scene[f"ped_{i}"] for i in range(N_PED)]
    origins = scene.env_origins
    n_env = args.num_envs
    sp.metric("rays_per_env", {"lidar": lidar.num_rays, "sonar": sonar.num_rays})
    sp.check("lidar_rays_1651_per_scanner", lidar.num_rays == 2 * 1651, lidar.num_rays, 2 * 1651)

    def place(i, xy):
        pose = torch.zeros((n_env, 7), device="cuda:0")
        pose[:, 0:2] = origins[:, 0:2] + torch.as_tensor(xy, device="cuda:0", dtype=torch.float32)
        pose[:, 2] = PED_Z
        pose[:, 6] = 1.0  # quaternion (x, y, z, w)
        peds[i].write_root_pose_to_sim_index(root_pose=pose)

    def settle():
        for _ in range(3):
            sim.step()
            scene.update(dt)

    robot: RigidObject = scene["robot"]

    def hits(sensor):
        """Range of every ray: hit minus world start (robot root + pattern start; the robot never rotates)."""
        starts_w = robot.data.root_pos_w.torch[:, None, :] + sensor.ray_starts.torch
        return torch.linalg.norm(sensor.data.ray_hits_w.torch - starts_w, dim=-1)

    # --- correctness -------------------------------------------------------------------------------
    for i in range(N_PED):
        place(
            i, (3.5 * math.cos(2 * math.pi * i / N_PED + 0.3), 3.5 * math.sin(2 * math.pi * i / N_PED + 0.3))
        )
    place(0, (1.5, 0.0))
    settle()
    _, dirs = lidar_rays("cpu")
    (fx, fy, _), _ = LIDARS[0]
    n1 = 1651

    def lidar_check(px, label):
        ang = math.atan2(0.0 - fy, px - fx)
        a = torch.atan2(dirs[:n1, 1], dirs[:n1, 0])
        j = int(torch.argmin(torch.abs(torch.atan2(torch.sin(a - ang), torch.cos(a - ang)))))
        got = hits(lidar)[:, j]
        # exact range along ray j to the capsule's section at the scan height: the scan plane
        # (0.197 m) cuts the bottom hemisphere (0 to 0.25 m), where the section radius is 0.244 m
        z = LIDARS[0][0][2]
        r = math.sqrt(PED_R**2 - (PED_R - z) ** 2) if z < PED_R else PED_R
        cx, cy = px - fx, 0.0 - fy
        b = cx * float(dirs[j, 0]) + cy * float(dirs[j, 1])
        exp = b - math.sqrt(b * b - (cx * cx + cy * cy - r * r))
        err = float(torch.nan_to_num(torch.abs(got - exp), nan=1e9, posinf=1e9).max())
        sp.check(
            f"lidar_capsule_{label}_all_envs", err <= 0.01, round(err, 5), f"<= 0.01 m (expected {exp:.4f})"
        )

    lidar_check(1.5, "through_glass")
    sdist = hits(sonar)
    per = 1 + SONAR_RINGS * SONAR_PER_RING
    front = sdist[:, :per]
    exp_glass = GLASS_X - GLASS_T / 2 - SONARS[0][0][0]
    err = float(torch.nan_to_num(torch.abs(front.min(dim=1).values - exp_glass), nan=1e9, posinf=1e9).max())
    sp.check(
        "sonar_front_sees_glass_all_envs", err <= 0.01, round(err, 5), f"<= 0.01 m (expected {exp_glass:.4f})"
    )
    place(0, (2.5, 0.0))
    settle()
    lidar_check(2.5, "after_move")

    # --- throughput --------------------------------------------------------------------------------
    phase = torch.arange(N_PED, device="cuda:0") * (2 * math.pi / N_PED)
    radius = 2.5 + 0.2 * torch.arange(N_PED, device="cuda:0")
    omega = 1.2 / radius  # 1.2 m/s walking speed
    t = time.time()
    for step in range(args.steps):
        tt = step * dt
        for i in range(N_PED):
            a = float(phase[i] + omega[i] * tt)
            place(i, (float(radius[i]) * math.cos(a), float(radius[i]) * math.sin(a)))
        sim.step()
        scene.update(dt)
    torch.cuda.synchronize()
    el = time.time() - t
    sp.metric("env_steps_per_s", round(args.steps * n_env / el, 1))
    sp.metric("steps_per_s", round(args.steps / el, 2))
    sp.metric("rays_per_s", round(args.steps * n_env * (lidar.num_rays + sonar.num_rays) / el, 0))
    finite = float(torch.isfinite(lidar.data.ray_hits_w.torch).all(dim=-1).float().mean())
    sp.metric("lidar_hit_fraction_last_step", round(finite, 4))


run_guarded(spike, body)
