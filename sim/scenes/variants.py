"""Per-environment T1 rooms for batched episodes: layout, clutter, people, start, speed jitter [design].

numpy only. ``draw`` turns an environment's room seed and people seed into its room: a layout from the
small family LAYOUTS (walled room open at the top, optionally a partition stub), 6 to 12 clutter items
(boxes and cylinders crossing the 0.197 m scan plane), the scripted drive of sim/tasks/commands.py with
v_x scaled by a jitter factor, 2 to 4 walking people, and the lighting and textures of its condition
(sim/randomisation/conditions.py). Clutter keeps CLEAR_M from the robot's ideal swept path (shapes and
the bumper outline taken as circumscribed circles, so the real gap is larger); people keep at least
0.25 m from the bumper outline at every 0.1 s, 0.7 m between axes and 0.35 m from walls and clutter
(the capsule radius plus 0.1 m). Draws: stream [room_seed, 0] for jitter and clutter, [room_seed, 1] for
the appearance, [people_seed, 2] for the people. None of these values is registered: docs/04 section 1.4
(ten to 30 obstacles, up to six people, 10 to 25 m routes) describes the T1 design distribution, which
is not yet registered; walking speeds are the 0.8 to 1.5 m/s stand-in.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from sim.scenes.people import PED_R, Person, pose
from sim.tasks import safety

LAYOUTS = {  # name: (inner size x, y in m, partitions as (cx, cy, sx, sy))
    "box-10x6": ((10.0, 6.0), ()),
    "box-11x7": ((11.0, 7.0), ()),
    "corridor-10x4.5": ((10.0, 4.5), ()),
    "stub-10x7": ((10.0, 7.0), ((1.0, 2.5, 0.1, 2.0),)),  # from the north wall down to y = 1.5 m
}
HEIGHT, WALL_T = 2.6, 0.1  # walls; the rooms are open at the top (sim/randomisation/conditions.py)
START = (1.0, -0.4)  # base_link start: 1 m from the west wall, y = -0.4 m, facing +x
JITTER = (0.8, 1.2)  # v_x scale of the script
WALL_SLOTS = 4 + max(len(p) for _, p in LAYOUTS.values())  # every environment has as many ray-cast targets
N_CLUTTER, CLUTTER_SLOTS = (6, 12), 12
BOX_SIDE, CYL_R, CLUTTER_H = (0.3, 1.0), (0.12, 0.3), (0.5, 1.3)
N_PEOPLE, PEOPLE_SLOTS = (2, 4), 4
SPEED, DWELL = (0.8, 1.5), (1.0, 5.0)
CLEAR_M, GAP_M = 0.35, 0.3  # clutter to swept path; clutter to clutter and partitions
PEOPLE_RGB = ((0.85, 0.15, 0.6), (0.6, 0.15, 0.85), (0.85, 0.1, 0.85), (0.7, 0.1, 0.7))
R_ROBOT = float(np.hypot(*safety.FOOTPRINT)) / 2  # circumscribed radius of the bumper outline
TRIES = 1000


@dataclass(frozen=True)
class Variant:
    env_id: int
    room_seed: int
    people_seed: int
    condition: str
    layout: str
    walls: tuple  # ((cx, cy, cz), (sx, sy, sz)) per wall, partitions last
    start: tuple[float, float, float]
    jitter: float
    clutter: tuple  # (kind, x, y, size, height, rgb) rows as sim/scenes/room.py
    people: tuple[Person, ...]
    appearance: dict

    @property
    def size(self) -> tuple[float, float]:
        return LAYOUTS[self.layout][0]

    def floor_rects(self) -> np.ndarray:
        """(W, 4) walls and partitions as (cx, cy, sx, sy): the floor plan."""
        return np.array([[c[0], c[1], s[0], s[1]] for c, s in self.walls])

    def scan_shapes(self, t: float, scene: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Rectangles (cx, cy, sx, sy) and circles (x, y, r) at the 0.197 m scan plane at time t: the
        walls, and with ``scene`` the clutter and the people (for sim/sensors/range.model_scan)."""
        from sim.scenes.people import scan_radius

        rects, circles = [list(r) for r in self.floor_rects()], []
        if scene:
            rects += [[x, y, *size] for kind, x, y, size, _, _ in self.clutter if kind == "box"]
            circles += [[x, y, size[0]] for kind, x, y, size, _, _ in self.clutter if kind == "cyl"]
            circles += [[*pose(p, t)[:2], scan_radius(0.197)] for p in self.people]
        return np.array(rects).reshape(-1, 4), np.array(circles).reshape(-1, 3)

    def record(self) -> dict:
        """Plain dict for manifests."""
        d = asdict(self)
        d["people"] = [asdict(p) for p in self.people]
        return d


def walls(layout: str) -> tuple:
    """Outer walls (inner faces on the room boundary) and partitions of a layout."""
    (lx, ly), parts = LAYOUTS[layout]
    hx, hy, z = lx / 2, ly / 2, HEIGHT / 2
    out = [
        ((hx + WALL_T / 2, 0.0, z), (WALL_T, ly + 2 * WALL_T, HEIGHT)),
        ((-hx - WALL_T / 2, 0.0, z), (WALL_T, ly + 2 * WALL_T, HEIGHT)),
        ((0.0, hy + WALL_T / 2, z), (lx, WALL_T, HEIGHT)),
        ((0.0, -hy - WALL_T / 2, z), (lx, WALL_T, HEIGHT)),
    ]
    return tuple(out + [((cx, cy, z), (sx, sy, HEIGHT)) for cx, cy, sx, sy in parts])


def uniform(rng: np.random.Generator, lo_hi) -> float:
    return float(rng.uniform(*lo_hi))


def draw(env_id: int, room_seed: int, people_seed: int, condition: str, seconds: float) -> Variant:
    """One environment's room, deterministic in its seeds, condition and episode length."""
    from sim.randomisation.conditions import appearance
    from sim.tasks.commands import ideal_path

    rng = np.random.default_rng([room_seed, 0])
    layout = list(LAYOUTS)[int(rng.integers(len(LAYOUTS)))]
    (lx, ly), _ = LAYOUTS[layout]
    start = (-lx / 2 + START[0], START[1], 0.0)
    jitter = uniform(rng, JITTER)
    path = ideal_path(start, jitter, seconds)
    wl = walls(layout)
    clutter = place_clutter(rng, lx, ly, wl[4:], path[::5, :2])
    people = place_people(np.random.default_rng([people_seed, 2]), lx, ly, wl, clutter, path, seconds)
    look = appearance(condition, np.random.default_rng([room_seed, 1]))
    return Variant(
        env_id, room_seed, people_seed, condition, layout, wl, start, jitter, clutter, people, look
    )


def place_clutter(rng, lx: float, ly: float, partitions, path_xy: np.ndarray) -> tuple:
    """Clutter rows, each kept CLEAR_M from the swept path and GAP_M from the others and the partitions."""
    n = int(rng.integers(N_CLUTTER[0], N_CLUTTER[1] + 1))
    taken = [(c[0], c[1], float(np.hypot(s[0], s[1])) / 2) for c, s in partitions]  # circles (x, y, r)
    rows = []
    for _ in range(n):
        for _ in range(TRIES):
            h = uniform(rng, CLUTTER_H)
            rgb = tuple(float(v) for v in rng.uniform(0.15, 0.85, 3))
            if rng.random() < 0.5:
                kind, size = "box", (uniform(rng, BOX_SIDE), uniform(rng, BOX_SIDE))
                r = float(np.hypot(*size)) / 2
            else:
                kind, size = "cyl", (uniform(rng, CYL_R),)
                r = size[0]
            x = float(rng.uniform(-lx / 2 + r + 0.1, lx / 2 - r - 0.1))
            y = float(rng.uniform(-ly / 2 + r + 0.1, ly / 2 - r - 0.1))
            if np.hypot(*(path_xy - (x, y)).T).min() < r + R_ROBOT + CLEAR_M:
                continue
            if any(np.hypot(x - a, y - b) < r + q + GAP_M for a, b, q in taken):
                continue
            taken.append((x, y, r))
            rows.append((kind, x, y, size, h, rgb))
            break
    return tuple(rows)


def place_people(rng, lx: float, ly: float, wl, clutter, path: np.ndarray, seconds: float) -> tuple:
    """People walking straight back and forth, across or along the room, clear of the robot and each other."""
    static = safety.obstacles(wl, clutter)
    t = np.arange(0.0, seconds, 0.1)
    every = path[:: round(0.1 / 0.02)]  # the path's 0.02 s steps at 0.1 s
    centres = every[:, :2]
    robot = [safety.to_world(safety.OUTLINE, p) for p in every]
    m = PED_R + 0.4  # path ends from the walls
    n = int(rng.integers(N_PEOPLE[0], N_PEOPLE[1] + 1))
    out, tracks = [], []
    for i in range(n):
        for _ in range(TRIES):
            if rng.random() < 0.5:  # across
                x = float(rng.uniform(-lx / 2 + m, lx / 2 - m))
                ends = [(x, -ly / 2 + m), (x, ly / 2 - m)]
            else:  # along
                y = float(rng.uniform(-ly / 2 + m, ly / 2 - m))
                a, b = sorted(rng.uniform(-lx / 2 + m, lx / 2 - m, 2))
                if b - a < 3.0:
                    continue
                ends = [(float(a), y), (float(b), y)]
            if rng.random() < 0.5:
                ends.reverse()
            speed, dwell = uniform(rng, SPEED), uniform(rng, DWELL)
            leg = float(np.hypot(*np.subtract(ends[1], ends[0]))) / speed + dwell
            p = Person(f"p{i}", tuple(ends), speed, uniform(rng, (0.0, 2 * leg)), dwell, PEOPLE_RGB[i])
            line = np.linspace(ends[0], ends[1], 100)
            if static_gap(line, static) < PED_R + 0.1:
                continue
            xy = np.array([pose(p, s)[:2] for s in t])
            near = np.flatnonzero(np.hypot(*(xy - centres).T) < R_ROBOT + PED_R + 0.25)
            if any(safety.point_distance(xy[k : k + 1], robot[k])[0] < PED_R + 0.25 for k in near):
                continue
            if any(np.hypot(*(xy - other).T).min() < 0.7 for other in tracks):
                continue
            out.append(p)
            tracks.append(xy)
            break
    return tuple(out)


def static_gap(points: np.ndarray, static) -> float:
    """Smallest distance of points to the static obstacles (polygons and circles)."""
    polys, circles = static
    d = min(float(safety.point_distance(points, q).min()) for q in polys)
    for x, y, r in circles:
        d = min(d, float(np.hypot(*(points - (x, y)).T).min()) - r)
    return d


def route(path: np.ndarray) -> np.ndarray:
    """Route waypoints from the ideal path: every 0.5 s and the end, repeats within 1 cm dropped."""
    pts = np.vstack([path[::25, :2], path[-1:, :2]])
    keep = [0] + [k for k in range(1, len(pts)) if np.hypot(*(pts[k] - pts[k - 1])) > 0.01]
    return pts[keep]


def spawn(env: str, v: Variant, textures: str, hide_clutter: bool) -> None:
    """Spawn the room of v under the environment prim ``env`` (Isaac Lab only, before the simulation starts).

    Floor, WALL_SLOTS walls and partitions (Wall_<k>), CLUTTER_SLOTS clutter items (Clutter_<k>) and two
    sphere lights 0.3 m below the wall tops. Unused slots, and every clutter slot when ``hide_clutter``,
    are invisible 20 m below the floor, so that every environment has as many ray-cast targets.
    """
    import isaaclab.sim as sim_utils
    from pxr import Sdf, UsdShade

    look = v.appearance
    lx, ly = v.size

    def textured(prim: str, size, part: dict, pos, visible: bool = True) -> None:
        """A cuboid with the texture, tint and scale of part, projected in world space."""
        material = sim_utils.PbrMdlCfg(
            diffuse_color_constant=(1.0, 1.0, 1.0),
            project_uvw=True,
            texture_scale=(part["scale"], part["scale"]),
        )
        cfg = sim_utils.CuboidCfg(size=size, visual_material=material, visible=visible)
        cfg.func(prim, cfg, translation=pos)
        shader = UsdShade.Shader(
            sim_utils.get_current_stage().GetPrimAtPath(f"{prim}/geometry/material/Shader")
        )
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
            f"{textures}/{part['texture']}.png"
        )
        shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(tuple(part["tint"]))
        shader.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)

    slab = (lx + 2 * WALL_T, ly + 2 * WALL_T, 0.02)
    textured(f"{env}/Floor", slab, look["floor"], (0.0, 0.0, -0.01))
    parked = ((0.0, 0.0, -20.0), (0.2, 0.2, 0.2))
    for k in range(WALL_SLOTS):
        pos, size = v.walls[k] if k < len(v.walls) else parked
        textured(f"{env}/Wall_{k}", size, look["wall"], pos, visible=k < len(v.walls))
    for k in range(CLUTTER_SLOTS):
        kind, x, y, size, h, rgb = (
            v.clutter[k] if k < len(v.clutter) else ("box", 0.0, 0.0, (0.2, 0.2), 0.2, (0.5,) * 3)
        )
        shown = k < len(v.clutter) and not hide_clutter
        mat = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(rgb))
        if kind == "box":
            cfg = sim_utils.CuboidCfg(size=(size[0], size[1], h), visual_material=mat, visible=shown)
        else:
            cfg = sim_utils.CylinderCfg(
                radius=size[0], height=h, axis="Z", visual_material=mat, visible=shown
            )
        cfg.func(f"{env}/Clutter_{k}", cfg, translation=(x, y, h / 2 if shown else -20.0))
    for k, x in enumerate((-lx / 4, lx / 4)):
        light = sim_utils.SphereLightCfg(
            intensity=look["intensity"],
            radius=look["light_radius"],
            enable_color_temperature=True,
            color_temperature=look["kelvin"],
        )
        light.func(f"{env}/Light_{k}", light, translation=(x, 0.0, HEIGHT - 0.3))
