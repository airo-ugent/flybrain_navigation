"""T1 room, first form: an 8 x 6 m room with walls and static clutter crossing the 0.197 m scan plane.

No glass; the walking people are sim/scenes/people.py. Walls and clutter are plain USD shapes (no
physics) under the environment namespace, named Wall_<k> and Clutter_<k> so the ray casters target
them by expression. Along the scripted path (sim/tasks/commands.py) the bumper outline keeps at
least 0.3 m from every clutter item and wall (checked in sim/tests). ``scene_cfg`` is Isaac Lab only.
"""

from __future__ import annotations

ROOM = (8.0, 6.0)  # m, x and y extent, centred on the environment origin
WALL_H, WALL_T = 2.0, 0.1
START = (-2.5, -0.8, 0.0)  # x, y, yaw of base_link
# (kind, x, y, size, height, rgb): kind "box" with size (sx, sy), "cyl" with size (radius,)
CLUTTER = (
    ("box", -1.5, 1.2, (0.5, 0.5), 0.8, (0.75, 0.35, 0.2)),
    ("cyl", 1.5, -1.0, (0.2,), 1.0, (0.2, 0.45, 0.75)),
    ("box", 2.2, 1.2, (0.4, 1.0), 0.6, (0.3, 0.6, 0.3)),
    ("cyl", -3.0, -2.2, (0.15,), 0.75, (0.6, 0.6, 0.2)),
    ("box", 0.5, 2.2, (1.2, 0.6), 0.75, (0.55, 0.4, 0.6)),
    ("cyl", -0.8, -2.2, (0.25,), 1.2, (0.8, 0.8, 0.8)),
)
WALL_RGB = ((0.7, 0.68, 0.62), (0.5, 0.55, 0.62), (0.66, 0.6, 0.5), (0.45, 0.5, 0.45))
TARGETS = ["{ENV_REGEX_NS}/Wall_[^/]*", "{ENV_REGEX_NS}/Clutter_[^/]*"]  # roots only (spike s5)


def walls() -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """(centre, size) of the four walls; inner faces on the room boundary."""
    hx, hy = ROOM[0] / 2, ROOM[1] / 2
    z = WALL_H / 2
    return [
        ((hx + WALL_T / 2, 0.0, z), (WALL_T, ROOM[1] + 2 * WALL_T, WALL_H)),
        ((-hx - WALL_T / 2, 0.0, z), (WALL_T, ROOM[1] + 2 * WALL_T, WALL_H)),
        ((0.0, hy + WALL_T / 2, z), (ROOM[0], WALL_T, WALL_H)),
        ((0.0, -hy - WALL_T / 2, z), (ROOM[0], WALL_T, WALL_H)),
    ]


def scene_cfg(num_envs: int, robot, cameras: dict, sensors: dict, people: dict):
    """InteractiveSceneCfg: ground, lights, room, the twin, its sensors, the people (cfgs from the caller)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg

    def shape(name, spawn, pos):
        return AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=spawn,
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        )

    def material(rgb):
        return sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(rgb))

    entries = {
        "ground": AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg()),
        "dome": AssetBaseCfg(
            prim_path="/World/dome", spawn=sim_utils.DomeLightCfg(intensity=800.0, color=(0.9, 0.9, 0.9))
        ),
        "sun": AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=1500.0)),
        "robot": robot,
        **cameras,
        **sensors,
        **people,
    }
    for k, (pos, size) in enumerate(walls()):
        entries[f"wall_{k}"] = shape(
            f"Wall_{k}", sim_utils.CuboidCfg(size=size, visual_material=material(WALL_RGB[k])), pos
        )
    for k, (kind, x, y, size, h, rgb) in enumerate(CLUTTER):
        if kind == "box":
            spawn = sim_utils.CuboidCfg(size=(size[0], size[1], h), visual_material=material(rgb))
        else:
            spawn = sim_utils.CylinderCfg(radius=size[0], height=h, axis="Z", visual_material=material(rgb))
        entries[f"clutter_{k}"] = shape(f"Clutter_{k}", spawn, (x, y, h / 2))
    cfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=ROOM[0] + 4.0)
    for name, value in entries.items():
        setattr(cfg, name, value)
    return cfg
