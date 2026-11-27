"""Ray-cast nanoScan3 pair and sonar ring on the twin base (Isaac Lab MultiMeshRayCaster).

Poses are the base URDF's (sim/assets/base/base.urdf), as in the WP0 spike s5. Rays are given in
base_link: each scanner sweeps 275 deg at 0.1667 deg (1,651 rays) about its boresight yaw in the
0.197 m plane; the nanoScan3 is mounted optics down (roll pi), so its own azimuth runs clockwise
seen from above; ``LIDAR_AZIMUTH`` is the base_link angle (counter-clockwise), the order recorded.
Each sonar is a cone of the axis and 3 rings of 8 rays at the 8 deg half-angle [placeholder: sonar
data sheet not read]; its reading is the shortest ray.
"""

from __future__ import annotations

import math

import numpy as np

LIDARS = {"S01": ((0.265, 0.2175, 0.197), math.pi / 4), "S02": ((-0.265, -0.2175, 0.197), -3 * math.pi / 4)}
LIDAR_FOV_DEG = (-137.5, 137.5)
LIDAR_RES_DEG = 0.1667
LIDAR_RANGE_M = 40.0
SONARS = {
    "front": ((0.3299, 0.0, 0.0385), 0.0),
    "front_left": ((0.304, 0.2565, 0.0385), math.pi / 4),
    "left": ((0.0, 0.2825, 0.0385), math.pi / 2),
    "rear_left": ((-0.304, 0.2565, 0.0385), 3 * math.pi / 4),
    "rear": ((-0.3299, 0.0, 0.0385), math.pi),
    "rear_right": ((-0.304, -0.2565, 0.0385), -3 * math.pi / 4),
    "right": ((0.0, -0.2825, 0.0385), -math.pi / 2),
    "front_right": ((0.304, -0.2565, 0.0385), -math.pi / 4),
}
SONAR_HALF_ANGLE_DEG = 8.0  # [placeholder]
SONAR_RANGE_M = 5.0  # [placeholder], as in spike s5
SONAR_RINGS, SONAR_PER_RING = 3, 8
N_LIDAR = math.ceil((LIDAR_FOV_DEG[1] - LIDAR_FOV_DEG[0]) / LIDAR_RES_DEG) + 1  # 1,651
N_SONAR_RAYS = 1 + SONAR_RINGS * SONAR_PER_RING


def lidar_azimuth() -> np.ndarray:
    """(2, 1651) base_link azimuth (rad) of every lidar ray, scanner order S01, S02."""
    a = np.radians(np.linspace(*LIDAR_FOV_DEG, N_LIDAR))
    return np.stack([a + yaw for _, yaw in LIDARS.values()])


def lidar_rays() -> tuple[np.ndarray, np.ndarray]:
    """Ray starts and directions (2 x 1651, 3) in base_link."""
    az = lidar_azimuth()
    starts = np.concatenate([np.tile(xyz, (N_LIDAR, 1)) for xyz, _ in LIDARS.values()])
    dirs = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=-1).reshape(-1, 3)
    return starts, dirs


def sonar_rays() -> tuple[np.ndarray, np.ndarray]:
    """Ray starts and directions (8 x 25, 3) in base_link, sonar order SONARS."""
    half = math.radians(SONAR_HALF_ANGLE_DEG)
    local = [(0.0, 0.0)]
    for ring in range(1, SONAR_RINGS + 1):
        local += [
            (half * ring / SONAR_RINGS, 2 * math.pi * k / SONAR_PER_RING) for k in range(SONAR_PER_RING)
        ]
    starts, dirs = [], []
    for xyz, yaw in SONARS.values():
        for t, phi in local:
            d = (math.cos(t), math.sin(t) * math.cos(phi), math.sin(t) * math.sin(phi))
            c, s = math.cos(yaw), math.sin(yaw)
            dirs.append((c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]))
            starts.append(xyz)
    return np.array(starts, dtype=float), np.array(dirs, dtype=float)


def ray_caster_cfg(prim_path: str, rays, max_distance: float, targets: list[str], tracked: list[str]):
    """MultiMeshRayCasterCfg on an existing body prim (base_link): a fixed pattern, static and moving targets.

    ``tracked`` are moving rigid bodies whose poses the caster follows each update (spike s5: one
    expression per body, never a pattern that also matches its geometry children).

    ``spawn=None``: Isaac Lab 3.0 EA never spawns a ray caster's own frame prim (seen 2026-10-07: a child
    path under base_link was not created), and the PhysX backend tracks the body itself.
    """
    import torch
    from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg
    from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
    from isaaclab.utils import configclass

    starts, dirs = (torch.tensor(a, dtype=torch.float32) for a in rays)

    @configclass
    class FixedPatternCfg(PatternBaseCfg):
        func = staticmethod(lambda cfg, device: (starts.to(device), dirs.to(device)))

    target = MultiMeshRayCasterCfg.RaycastTargetCfg
    return MultiMeshRayCasterCfg(
        prim_path=prim_path,
        spawn=None,
        ray_alignment="base",
        max_distance=max_distance,
        pattern_cfg=FixedPatternCfg(),
        mesh_prim_paths=[
            *(target(prim_expr=t, track_mesh_transforms=False) for t in targets),
            *(target(prim_expr=t, track_mesh_transforms=True) for t in tracked),
        ],
    )


def ranges(sensor) -> np.ndarray:
    """(num_envs, num_rays) range of every ray from its world start; inf for a miss."""
    from isaaclab.utils.math import quat_apply

    pos = sensor.data.pos_w.torch
    quat = sensor.data.quat_w.torch
    local = sensor.ray_starts.torch
    starts = pos[:, None, :] + quat_apply(quat[:, None, :].expand(-1, local.shape[1], -1), local)
    d = (sensor.data.ray_hits_w.torch - starts).norm(dim=-1)
    return d.detach().cpu().numpy()


def hits(scan: np.ndarray) -> np.ndarray:
    """Lidar hits of one step (2 x 1651 ranges) in base_link (N x 2), both scanners, misses dropped."""
    az = lidar_azimuth()
    pts = []
    for i, (xyz, _) in enumerate(LIDARS.values()):
        ok = np.isfinite(scan[i])
        pts.append(
            np.stack([xyz[0] + scan[i, ok] * np.cos(az[i, ok]), xyz[1] + scan[i, ok] * np.sin(az[i, ok])], 1)
        )
    return np.concatenate(pts)


def model_scan(pose, rects: np.ndarray, circles: np.ndarray) -> np.ndarray:
    """(2, 1651) lidar ranges at planar pose (x, y, yaw) against a 2D scene at the scan plane: axis-aligned
    rectangles (cx, cy, sx, sy) and circles (x, y, r) in the room frame; inf for a miss (checks only)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    az = lidar_azimuth() + pose[2]
    o = np.array([[pose[0] + c * x - s * y, pose[1] + s * x + c * y] for (x, y, _), _ in LIDARS.values()])
    o = np.broadcast_to(o[:, None, :], (*az.shape, 2))
    d = np.stack([np.cos(az), np.sin(az)], -1)
    best = np.full(az.shape, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for cx, cy, sx, sy in np.asarray(rects, dtype=float).reshape(-1, 4):  # slab method
            lo = (np.array([cx - sx / 2, cy - sy / 2]) - o) / d
            hi = (np.array([cx + sx / 2, cy + sy / 2]) - o) / d
            t0 = np.nanmax(np.minimum(lo, hi), -1)
            t1 = np.nanmin(np.maximum(lo, hi), -1)
            best = np.where((t1 >= t0) & (t0 > 0) & (t0 < best), t0, best)
    for x, y, r in np.asarray(circles, dtype=float).reshape(-1, 3):
        f = o - np.array([x, y])
        b = (f * d).sum(-1)
        disc = b**2 - ((f**2).sum(-1) - r**2)
        t = -b - np.sqrt(np.maximum(disc, 0.0))
        best = np.where((disc >= 0) & (t > 0) & (t < best), t, best)
    return np.where(best <= LIDAR_RANGE_M, best, np.inf)
