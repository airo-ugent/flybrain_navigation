"""The T1 scene set (PI decision 25, docs/04 section 1.4): parametric rooms drawn from an episode seed.

numpy only, except ``spawn`` (Isaac Lab). Every distribution value lives in
experiments/E3_closedloop/t1_scenes.yaml with its comment; none is registered (docs/04 registers the T1
scene configuration in October 2026), so every room is a smoke until the registration note is filed.

``draw`` turns an episode seed into a room. The floor plan: four outer walls round a footprint, one block
that shapes it (an L or U corridor, a corridor into a room, a central island; a box has none), reflected
at random, and partitions from the outer walls; every gap between floor-plan pieces is at least the
minimum passage width. Start and goal: from a free start cell the grid planner
(flybrain.teacher.planner.cost_to_go, with the teacher's inflation) gives the path length to every cell,
and the goal is a cell whose length is near a uniform draw from the path range. The stored path is the
route's (``planner.path`` on the floor plan inflated by the footprint radius, as sim/scenes/route.of_room,
any-angle and a little shorter), and its length must lie in the range; both poses face along it.
Clutter (boxes and cylinders crossing the 0.197 m scan plane) keeps its gap from the floor plan and each
other, its distance from start and goal, a corridor along the path (its circumscribed circle at least the
footprint's circumscribed radius plus path_clear_m from the path's centreline; half of the items lie in a
band near_path_m wide just beyond it), and leaves start and goal joined through free space at least the
minimum passage wide. People walk random free-space polylines back and forth, only where the floor plan
is walkable (``walkable``: sections at least people.min_width_m wide, PI decision 28; the robot's route may
still cross narrower ones; a plan with no walkable cell keeps no walkers, PI decision 32), with the
clearance rules of sim/scenes/people.py: 0.35 m from walls and clutter, 0.7 m between capsule axes at every
0.1 s of the episode, 0.25 m from the bumper outline at the start and goal poses, all checked on the walk
without the robot (whose path is not known here). In an
episode they yield to the robot under the rule of people.Crowd (``crowd``). Lights and textures as the
old rooms (sim/randomisation/conditions.py), two lights at the free points nearest (+-x/4, 0).
Draw streams: [seed, 0] floor plan, start and goal; [seed, 1] appearance; [seed, 2] clutter;
[seed, 3] people. Training and evaluation seeds are disjoint ranges (``seed``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from flybrain.metrics import free_space
from flybrain.metrics.free_space import FloorPlan
from flybrain.teacher import grid as G
from flybrain.teacher import planner
from flybrain.teacher.mppi import R_BODY
from sim.scenes import route
from sim.scenes.people import PED_R, Crowd, Person, Yield, pose, scan_radius
from sim.scenes.variants import uniform
from sim.tasks import safety

CONFIG = Path(__file__).resolve().parents[2] / "experiments" / "E3_closedloop" / "t1_scenes.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
HEIGHT, WALL_T = CFG["wall_m"]
R_ROBOT = float(np.hypot(*safety.FOOTPRINT)) / 2  # circumscribed radius of the bumper outline
FAMILIES = tuple(CFG["families"])
# Isaac Lab slots, so that every environment has as many ray-cast targets: outer walls, one block, partitions
WALL_SLOTS = 4 + 1 + max(f["partitions"][1] for f in CFG["families"].values())
CLUTTER_SLOTS = CFG["clutter"]["n"][1]
PEOPLE_SLOTS = CFG["people"]["n"][1]
SPACING = CFG["footprint_m"][0][1] + 2 * WALL_T + 4.0  # m between environment origins
PEOPLE_RGB = ((0.85, 0.15, 0.6), (0.6, 0.15, 0.85), (0.85, 0.1, 0.85), (0.7, 0.1, 0.7), (0.95, 0.3, 0.75),
              (0.5, 0.1, 0.6))  # fmt: skip


@dataclass(frozen=True)
class Room:
    env_id: int
    seed: int
    condition: str
    family: str
    shape: str
    size: tuple[float, float]  # inner footprint, x and y
    walls: tuple  # ((cx, cy, cz), (sx, sy, sz)): outer walls, then the block and the partitions
    start: tuple[float, float, float]  # base_link x, y, yaw
    goal: tuple[float, float, float]
    path: np.ndarray  # (N, 2) the planner path from start to goal on the floor plan
    path_m: float
    clutter: tuple  # (kind, x, y, size, height, rgb) rows as sim/scenes/room.py
    people: tuple[Person, ...]
    lights: tuple  # (x, y) of the two lights
    appearance: dict

    def floor_rects(self) -> np.ndarray:
        """(W, 4) walls, block and partitions as (cx, cy, sx, sy): the floor plan."""
        return np.array([[c[0], c[1], s[0], s[1]] for c, s in self.walls])

    def scan_shapes(self, people=None) -> tuple[np.ndarray, np.ndarray]:
        """Rectangles (cx, cy, sx, sy) and circles (x, y, r) at the 0.197 m scan plane: the floor plan, and
        unless ``people`` is None the clutter and the people at ``people`` ((N, >= 2) x, y first)."""
        rects, circles = [list(r) for r in self.floor_rects()], []
        if people is not None:
            rects += [[x, y, *size] for kind, x, y, size, _, _ in self.clutter if kind == "box"]
            circles += [[x, y, size[0]] for kind, x, y, size, _, _ in self.clutter if kind == "cyl"]
            circles += [[*xy[:2], scan_radius(0.197)] for xy in people]
        return np.array(rects).reshape(-1, 4), np.array(circles).reshape(-1, 3)

    def static(self) -> FloorPlan:
        """The floor plan and the clutter as exact shapes."""
        return static_plan(self.floor_rects(), self.clutter)

    def record(self) -> dict:
        """Plain dict for manifests."""
        d = asdict(self)
        d["path"] = np.round(self.path, 3).tolist()
        d["people"] = [asdict(p) for p in self.people]
        return d


def crowd(room: Room, dt: float) -> Crowd:
    """The room's people under the yield rule of t1_scenes.yaml (people.yield), stepped dt at a time."""
    c = CFG["people"]
    rule = Yield(**c["yield"], wall_clear_m=c["wall_clear_m"], axis_gap_m=c["axis_gap_m"])
    return Crowd(room.people, rule, room.static(), dt)


def static_plan(rects, clutter) -> FloorPlan:
    """Floor-plan rectangles plus clutter rows as one FloorPlan of exact shapes."""
    return shapes([*rects, *[(x, y, *s) for k, x, y, s, _, _ in clutter if k == "box"]],
                  [(x, y, s[0]) for k, x, y, s, _, _ in clutter if k == "cyl"])  # fmt: skip


def seed(split: str, i: int) -> int:
    """Episode seed i of the training or evaluation list; the two ranges never meet."""
    if not 0 <= i < CFG["seeds"]["per_split"]:
        raise ValueError(f"seed index {i} outside [0, {CFG['seeds']['per_split']})")
    return CFG["seeds"][split] + i


def rect_gap(a, b) -> float:
    """Distance between axis-aligned rectangles (cx, cy, sx, sy); 0 when they touch or overlap."""
    dx = max(abs(a[0] - b[0]) - (a[2] + b[2]) / 2, 0.0)
    dy = max(abs(a[1] - b[1]) - (a[3] + b[3]) / 2, 0.0)
    return math.hypot(dx, dy)


def shapes(rects=(), circles=()) -> FloorPlan:
    """The shapes as a FloorPlan, for its exact clearance (no inflation)."""
    return FloorPlan(np.array(rects, float).reshape(-1, 4), np.array(circles, float).reshape(-1, 3), 0.0)


def floor_plan(rng: np.random.Generator, family: str) -> tuple[str, tuple[float, float], list]:
    """(shape, footprint, rects): outer walls, the shaping block (reflected at random), the partitions."""
    fam = CFG["families"][family]
    names, weights = zip(*fam["shapes"].items(), strict=True)
    shape = names[rng.choice(len(names), p=np.array(weights) / sum(weights))]
    lx, ly = (uniform(rng, r) for r in CFG["footprint_m"])
    hx, hy, w, t = lx / 2, ly / 2, uniform(rng, CFG["corridor_m"]), WALL_T
    rects = [(hx + t / 2, 0.0, t, ly + 2 * t), (-hx - t / 2, 0.0, t, ly + 2 * t),
             (0.0, hy + t / 2, lx, t), (0.0, -hy - t / 2, lx, t)]  # fmt: skip
    run = uniform(rng, CFG["corridor_share"]) * lx
    ix, iy = uniform(rng, CFG["island_share"]) * hx, uniform(rng, CFG["island_share"]) * hy
    block = {  # (x0, y0, x1, y1) before reflection
        "box": None,
        "L": (-hx + w, -hy + w, hx, hy),
        "U": (-hx + w, -hy + w, hx - w, hy),
        "corridor_room": (-hx, -hy + w, -hx + run, hy),
        "island": (-ix, -iy, ix, iy),
    }[shape]
    if block is not None:
        fx, fy = rng.choice([-1.0, 1.0], 2)
        x0, y0, x1, y1 = block
        rects.append((fx * (x0 + x1) / 2, fy * (y0 + y1) / 2, x1 - x0, y1 - y0))
    w_min = CFG["min_passage_m"]
    for _ in range(int(rng.integers(fam["partitions"][0], fam["partitions"][1] + 1))):
        for _ in range(CFG["tries"]):
            side = int(rng.integers(4))  # the outer wall it grows from: east, west, north, south
            along = (ly, ly, lx, lx)[side]
            reach = uniform(rng, CFG["partition_share"]) * (lx, lx, ly, ly)[side]
            u = float(rng.uniform(-along / 2 + w_min, along / 2 - w_min))
            sign = (1, -1, 1, -1)[side]
            p = (sign * (hx - reach / 2), u, reach, t) if side < 2 else (u, sign * (hy - reach / 2), t, reach)
            if all(rect_gap(p, q) >= w_min for k, q in enumerate(rects) if k != side):
                rects.append(p)
                break
    return shape, (lx, ly), rects


def heading(path: np.ndarray, ahead: float = 1.0) -> float:
    """Direction from the first path point to the point ``ahead`` metres along the path."""
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    d = path[min(int(np.searchsorted(arc, ahead)), len(path) - 1)] - path[0]
    return math.atan2(d[1], d[0])


def draw(env_id: int, episode_seed: int, condition: str) -> Room:
    """One environment's room, deterministic in its episode seed and condition."""
    from sim.randomisation.conditions import appearance

    rng = np.random.default_rng([episode_seed, 0])
    family = FAMILIES[int(rng.integers(len(FAMILIES)))]
    (lo, hi), tol = CFG["path_m"], CFG["path_tolerance_m"]
    for _ in range(CFG["tries"]):
        shape, (lx, ly), rects = floor_plan(rng, family)
        grid = G.floor_plan(rects, (-lx / 2 - WALL_T, -ly / 2 - WALL_T, lx / 2 + WALL_T, ly / 2 + WALL_T))
        ny, nx = grid.occ.shape
        xy = np.stack(np.meshgrid(*(grid.origin[i] + (np.arange(n) + 0.5) * grid.res
                                    for i, n in enumerate((nx, ny)))), -1)  # fmt: skip
        clear = shapes(rects).clearance(xy.reshape(-1, 2)).reshape(ny, nx)
        ends = np.argwhere(clear >= R_ROBOT + CFG["end_clear_m"])
        a = ends[rng.integers(len(ends))]
        length = uniform(rng, (lo, hi))
        for _ in range(2):  # a random start, else the end cell farthest from it (near the plan's diameter)
            ctg = planner.cost_to_go(grid, G.clearance(grid) > R_BODY, xy[a[0], a[1]])
            d = np.where(np.isfinite(ctg[ends[:, 0], ends[:, 1]]), ctg[ends[:, 0], ends[:, 1]], -1.0)
            ok = ends[(np.abs(d - length) <= tol) & (d >= lo) & (d <= hi)]
            if len(ok):
                break
            a = ends[np.argmax(d)]
        else:
            continue  # this plan offers no path of that length: a new plan and a new length
        b = ok[rng.integers(len(ok))]
        start_xy, goal_xy = xy[a[0], a[1]], xy[b[0], b[1]]
        try:  # the route's planner (as sim/scenes/route.of_room): any-angle, a little shorter than the grid's
            path = planner.path(free_space.plan_of(rects, safety.OUTLINE), start_xy, goal_xy)
        except ValueError:
            continue
        path_m = float(np.hypot(*np.diff(path, axis=0).T).sum())
        if not lo <= path_m <= hi:
            continue
        start = (*map(float, start_xy), heading(path))
        goal = (*map(float, goal_xy), heading(path[::-1]) + math.pi)
        clutter = place_clutter(
            np.random.default_rng([episode_seed, 2]), (lx, ly), xy, clear, rects, path, start, goal, (a, b)
        )
        if len(clutter) < CFG["clutter"]["n"][0]:
            continue
        static = static_plan(rects, clutter)
        walk = walkable(clear, grid.res, CFG["people"]["min_width_m"])
        pts = xy.reshape(-1, 2)
        free = pts[(static.clearance(pts) >= CFG["people"]["wall_clear_m"]) & walk.ravel()]
        people = place_people(np.random.default_rng([episode_seed, 3]), free, static, start, goal, grid, walk)
        if walk.any() and len(people) < CFG["people"]["n"][0]:
            continue  # nobody fits: a new plan, as for too little clutter; no walkable cell keeps nobody
        lit = np.argwhere(clear >= 0.5)
        lights = tuple(
            tuple(map(float, xy[tuple(lit[np.argmin(np.hypot(*(xy[lit[:, 0], lit[:, 1]] - (x, 0.0)).T))])]))
            for x in (-lx / 4, lx / 4)
        )
        walls = tuple(((cx, cy, HEIGHT / 2), (sx, sy, HEIGHT)) for cx, cy, sx, sy in rects)
        look = appearance(condition, np.random.default_rng([episode_seed, 1]))
        return Room(env_id, episode_seed, condition, family, shape, (lx, ly), walls, start, goal, path,
                    path_m, clutter, people, lights, look)  # fmt: skip
    raise RuntimeError(f"no room for seed {episode_seed} in {CFG['tries']} tries")


def place_clutter(rng, footprint, xy, clear, rects, path, start, goal, cells) -> tuple:
    """Clutter rows (as sim/scenes/room.py) that keep the start and goal cells (``cells``) joined through
    free space at least the minimum passage wide; ``clear`` is the floor plan's clearance at the cell
    centres ``xy``."""
    c = CFG["clutter"]
    n = int(rng.integers(c["n"][0], c["n"][1] + 1))
    n_near = round(c["near_path_share"] * n)
    lx, ly = footprint
    line, corridor = route.path(path, 0.02), R_ROBOT + c["path_clear_m"]
    floor = shapes(rects)
    cells = [tuple(cell) for cell in cells]
    keep = R_ROBOT + CFG["end_clear_m"]
    taken, rows = [], []
    for k in range(n):
        for _ in range(CFG["tries"]):
            h = uniform(rng, c["height_m"])
            rgb = tuple(float(v) for v in rng.uniform(0.15, 0.85, 3))
            if rng.random() < 0.5:
                kind, size = "box", (uniform(rng, c["box_side_m"]), uniform(rng, c["box_side_m"]))
                r = float(np.hypot(*size)) / 2
            else:
                kind, size = "cyl", (uniform(rng, c["cyl_radius_m"]),)
                r = size[0]
            if k < n_near:  # in the band just beyond the corridor
                ang = rng.uniform(0, 2 * math.pi)
                rad = r + corridor + c["near_path_m"] * math.sqrt(rng.random())
                x, y = line[rng.integers(len(line))] + rad * np.array([math.cos(ang), math.sin(ang)])
            else:
                x, y = rng.uniform(-lx / 2, lx / 2), rng.uniform(-ly / 2, ly / 2)
            x, y = float(x), float(y)
            if np.hypot(*(line - (x, y)).T).min() < r + corridor:
                continue
            if floor.clearance([(x, y)])[0] < r + c["gap_m"]:
                continue
            if any(math.hypot(x - a, y - b) < r + q + c["gap_m"] for a, b, q in taken):
                continue
            if min(math.hypot(x - p[0], y - p[1]) for p in (start, goal)) < r + keep:
                continue
            item = shapes([(x, y, *size)]) if kind == "box" else shapes((), [(x, y, r)])
            new = np.minimum(clear, item.clearance(xy.reshape(-1, 2)).reshape(clear.shape))
            if not joined(new >= CFG["min_passage_m"] / 2, *cells):
                continue
            clear = new
            taken.append((x, y, r))
            rows.append((kind, x, y, size, h, rgb))
            break
    return tuple(rows)


def joined(free: np.ndarray, a, b) -> bool:
    """Whether cells a and b lie in one 8-connected free region."""
    from scipy.ndimage import label

    lab, _ = label(free, structure=np.ones((3, 3)))
    return bool(lab[a] and lab[a] == lab[b])


def walkable(clear: np.ndarray, res: float, width: float) -> np.ndarray:
    """Cells in a section at least ``width`` wide: within width / 2 of a cell centre whose floor-plan
    clearance ``clear`` (walls, block and partitions; clutter excluded) is at least width / 2, so every
    walkable cell lies in a free disc of diameter ``width`` (the floor plan's opening by that disc)."""
    from scipy.ndimage import distance_transform_edt

    centres = clear >= width / 2
    return centres.any() & (distance_transform_edt(~centres) * res <= width / 2)  # no centre: none walkable


def place_people(
    rng, free: np.ndarray, static: FloorPlan, start, goal, grid: G.Grid, walk: np.ndarray
) -> tuple:
    """Up to PEOPLE_SLOTS people on polylines through random free points (``free``, (M, 2)) under the
    people.py clearance rules, every point of every leg in a walkable cell (``walk`` on ``grid``); a person
    with no valid path in CFG["tries"] draws is left out (everyone, when no point is free)."""
    if not len(free):
        return ()
    c = CFG["people"]
    t = np.arange(0.0, CFG["seconds"], 0.1)
    ends = np.array([start[:2], goal[:2]])
    away = R_ROBOT + PED_R + c["robot_clear_m"]  # the outline at any yaw keeps robot_clear from the capsule

    def clear(line: np.ndarray) -> bool:
        far = np.hypot(*(line[:, None] - ends[None]).transpose(2, 0, 1)).min() >= away
        return (
            far and walk[G.cells(grid, line)[:2]].all() and static.clearance(line).min() >= c["wall_clear_m"]
        )

    def pick(prev=None):
        """A free point clear of start and goal, or one a clear leg of at least leg_min_m from prev."""
        for _ in range(CFG["tries"]):
            q = free[rng.integers(len(free))]
            if prev is None:
                if clear(q[None]):
                    return q
            elif np.hypot(*(q - prev)) >= c["leg_min_m"] and clear(route.path((prev, q), 0.05)):
                return q
        return None

    out, tracks = [], []
    for i in range(int(rng.integers(c["n"][0], c["n"][1] + 1))):
        for _ in range(CFG["tries"]):
            pts = [pick()]
            for _ in range(int(rng.integers(c["waypoints"][0], c["waypoints"][1] + 1)) - 1):
                q = None if pts[0] is None else pick(pts[-1])
                if q is None:
                    break
                pts.append(q)
            if len(pts) < 2:
                continue
            pts = np.array(pts)
            speed, dwell = uniform(rng, c["speed"]), uniform(rng, c["dwell"])
            leg = float(np.hypot(*np.diff(pts, axis=0).T).sum()) / speed + dwell
            p = Person(f"p{i}", tuple(map(tuple, pts.tolist())), speed, uniform(rng, (0.0, 2 * leg)), dwell,
                       PEOPLE_RGB[i])  # fmt: skip
            xy = np.array([pose(p, s)[:2] for s in t])
            if any(np.hypot(*(xy - o).T).min() < c["axis_gap_m"] for o in tracks):
                continue
            out.append(p)
            tracks.append(xy)
            break
    return tuple(out)


def spawn(env: str, room: Room, textures: str, hide_clutter: bool) -> None:
    """Spawn ``room`` under the environment prim ``env`` (Isaac Lab only, before the simulation starts).

    As sim/scenes/variants.spawn, with the T1 slots: floor, WALL_SLOTS walls, block and partitions
    (Wall_<k>), CLUTTER_SLOTS clutter items (Clutter_<k>) and the two sphere lights 0.3 m below the wall
    tops at ``room.lights``. Unused slots, and every clutter slot when ``hide_clutter``, are invisible 20 m
    below the floor, so that every environment has as many ray-cast targets.
    """
    import isaaclab.sim as sim_utils
    from pxr import Sdf, UsdShade

    look = room.appearance
    lx, ly = room.size

    def textured(prim: str, size, part: dict, pos, visible: bool = True) -> None:
        """A cuboid with the texture, tint and scale of part, projected in world space."""
        material = sim_utils.PbrMdlCfg(
            diffuse_color_constant=(1.0, 1.0, 1.0), project_uvw=True, texture_scale=(part["scale"],) * 2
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

    textured(f"{env}/Floor", (lx + 2 * WALL_T, ly + 2 * WALL_T, 0.02), look["floor"], (0.0, 0.0, -0.01))
    parked = ((0.0, 0.0, -20.0), (0.2, 0.2, 0.2))
    for k in range(WALL_SLOTS):
        pos, size = room.walls[k] if k < len(room.walls) else parked
        textured(f"{env}/Wall_{k}", size, look["wall"], pos, visible=k < len(room.walls))
    for k in range(CLUTTER_SLOTS):
        kind, x, y, size, h, rgb = (
            room.clutter[k] if k < len(room.clutter) else ("box", 0.0, 0.0, (0.2, 0.2), 0.2, (0.5,) * 3)
        )
        shown = k < len(room.clutter) and not hide_clutter
        mat = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(rgb))
        if kind == "box":
            cfg = sim_utils.CuboidCfg(size=(size[0], size[1], h), visual_material=mat, visible=shown)
        else:
            cfg = sim_utils.CylinderCfg(
                radius=size[0], height=h, axis="Z", visual_material=mat, visible=shown
            )
        cfg.func(f"{env}/Clutter_{k}", cfg, translation=(x, y, h / 2 if shown else -20.0))
    for k, (x, y) in enumerate(room.lights):
        light = sim_utils.SphereLightCfg(
            intensity=look["intensity"],
            radius=look["light_radius"],
            enable_color_temperature=True,
            color_temperature=look["kelvin"],
        )
        light.func(f"{env}/Light_{k}", light, translation=(x, y, HEIGHT - 0.3))
