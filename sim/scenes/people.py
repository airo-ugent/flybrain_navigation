"""Walking people as rigid capsule proxies on registered paths (docs/06 issue 21, spike s5's form).

Each person walks a polyline back and forth at a constant speed, standing ``dwell`` seconds at each
end, ``offset`` seconds into that cycle at t = 0. The capsule (radius 0.25 m, 1.7 m tall) is
kinematic, collision-free, rendered for the eyes and tracked by both ray casters as
``{ENV_REGEX_NS}/Ped_<i>`` (one target per capsule, spike s5). Speeds lie in the 0.8 to 1.5 m/s
walking range of the task brief [design: the T1 design distribution is not registered;
wp1-time-scaling.md proposes 0.5 to 1.4 m/s]. Paths, speeds and timing were searched by hand for one
lane crossing, one head-on approach beside the lane and one approach to the stopped robot under the
scripted drive of sim/tasks/commands.py, with at least 0.25 m between a capsule and the bumper
outline, 0.7 m between capsule axes and 0.35 m from a capsule axis to any wall or clutter (checked in
sim/tests). These scripted people (``pose``, ``PEOPLE``) never react to the robot. ``people_cfgs`` is Isaac
Lab only.

T1 people yield to the robot (``Crowd``, sim/tasks/t1_batch.py; values [design] in
experiments/E3_closedloop/t1_scenes.yaml, people.yield). Each walks its path as ``pose`` does, on its own walk
clock. When any point of the robot's bumper outline lies within d_m of the person's axis and within
half_angle_deg of their heading, the person yields; a yielding person keeps yielding while the outline stays
within d_m + hyst_m and half_angle_deg + hyst_deg (hysteresis). The cone is read from the person's pose when
they first yielded (``anchor``) until they walk on at their full speed, so a step aside does not carry it off
the robot. Yielding, they slow to a stop over stop_s (the clock's rate falls linearly to zero), and once
stopped step aside by side_m, at their walking speed, to the side away from the robot's centre (the right on a
tie), if every point of that step keeps wall_clear_m from the floor plan and clutter; else they stand on their
path. When the robot has left the cone they step back onto their path at walking speed, if every point of that
step keeps pass_m from the robot's outline (else they stand where they are), then walk on along it, regaining
their speed over stop_s. The time stood and the side chosen carry over a robot that re-enters the cone before
the person walks on, aside or on their path; they reset once the person is back on their path at their full
speed. After standing wait_s in all (yielding, or waiting to step back) they walk round the robot instead
(``detour``): at walking speed along three straight legs, to pass_m plus the capsule radius beside the robot
outline's near end on their free side, along it to its far end, and back onto their path that far beyond it,
then on along the path. The side away from the robot's centre is tried first (the right on a tie), then the
other; a side is free when every point of the legs keeps wall_clear_m from the floor plan and clutter,
axis_gap_m from the other people where they stand now and pass_m (or the clearance the person has now, if
less) from the robot's outline where it stands now. With no free side they stand and try again at the next
step; after turn_s more they turn back (``turn``): at walking speed first back onto their path if aside
(retracing the step aside), then back along it to its last point at least back_m (capsule to outline) from the
robot where it stands then, on the leg they are on (at most to its start), every step keeping pass_m from the
robot's outline (else they stand where they are), and stand there until the robot has left their cone
(anchored and widened as above) and every point of their path from there to where they turned keeps pass_m
from its outline; then they walk on under the yield rule. A detouring person does not yield, and stands before
the last leg (back onto the path) until every point of it keeps pass_m from the robot's outline where it
stands then. The people are deterministic given the room and the robot's poses; they do not yield to each
other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sim.scenes import route
from sim.tasks import safety

PED_R, PED_CYL = 0.25, 1.2  # capsule radius and cylinder length (m): 1.7 m tall
PED_Z = PED_R + PED_CYL / 2  # capsule centre height (feet on the floor)


@dataclass(frozen=True)
class Person:
    name: str
    path: tuple[tuple[float, float], ...]  # room frame (m), walked back and forth
    speed: float  # m/s
    offset: float  # s into the walk at t = 0
    dwell: float  # s standing at each end of the path
    rgb: tuple[float, float, float]


# [design] crossing the robot's lane, a head-on approach beside it, an approach to its final stop
PEOPLE = (
    Person("cross", ((0.8, -2.55), (0.8, 1.5)), 1.0, 21.5, 8.0, (0.85, 0.15, 0.6)),
    Person("approach", ((1.6, 0.75), (-0.9, 0.75)), 1.2, 4.5, 8.0, (0.6, 0.15, 0.85)),
    Person("stopped", ((-3.45, 2.5), (-3.45, 0.1)), 1.4, 8.5, 8.0, (0.85, 0.1, 0.85)),
)


def scan_radius(z: float) -> float:
    """Radius of the capsule's horizontal section at height z (m), e.g. the 0.197 m scan plane."""
    if z < PED_R:
        return math.sqrt(PED_R**2 - (PED_R - z) ** 2)
    if z <= PED_R + PED_CYL:
        return PED_R
    return 0.0


def pose(p: Person, t: float) -> np.ndarray:
    """(x, y, heading) of person p at time t (s)."""
    pts = np.asarray(p.path, dtype=float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    total = seg.sum()
    leg = total / p.speed + p.dwell  # one way and the pause at its end
    u = (p.offset + t) % (2 * leg)
    back = u >= leg
    s = min((u - leg if back else u) * p.speed, total)
    s = total - s if back else s
    i = min(int(np.searchsorted(np.cumsum(seg), s, side="right")), len(seg) - 1)
    a, b = pts[i], pts[i + 1]
    f = (s - seg[:i].sum()) / seg[i]
    d = (a - b) if back else (b - a)
    return np.array([*(a + f * (b - a)), math.atan2(d[1], d[0])])


@dataclass(frozen=True)
class Yield:
    """The yield rule's values (t1_scenes.yaml, people.yield, plus people.wall_clear_m)."""

    d_m: float  # reach of the cone ahead of the person's axis
    half_angle_deg: float  # cone half-angle about their heading
    stop_s: float  # time to slow from walking to standing (and back)
    wait_s: float  # longest stand before walking round the robot
    side_m: float  # step aside
    pass_m: float  # capsule to the robot's outline on a detour
    wall_clear_m: float  # capsule axis to walls and clutter during a step aside or a detour
    axis_gap_m: float  # capsule axis to the other people's axes on a detour
    hyst_m: float  # a yielding person's cone reaches this much farther
    hyst_deg: float  # and is this much wider
    turn_s: float  # stand this long after wait_s with no free detour side, then turn back
    back_m: float  # capsule to the robot's outline where a turning-back person waits


# the bumper outline's perimeter in base_link, every 5 cm or less
_EDGES = zip(safety.OUTLINE, np.roll(safety.OUTLINE, -1, 0), strict=True)
_RIM = np.concatenate([a + np.linspace(0, 1, 16, endpoint=False)[:, None] * (b - a) for a, b in _EDGES])


class Crowd:
    """A room's people under the yield rule, stepped dt at a time against the robot's pose."""

    def __init__(self, people, rule: Yield, static, dt: float):
        """``static`` has ``clearance(points) -> distances`` (the floor plan and clutter, a FloorPlan)."""
        n = len(people)
        self.people, self.rule, self.static, self.dt = tuple(people), rule, static, dt
        self.clock = np.zeros(n)  # the time each person's path is read at
        self.rate = np.ones(n)  # walking speed as a share of the person's own
        self.yielding = np.zeros(n, bool)
        self.stood = np.zeros(n)  # s standing in this yield
        self.passing = np.zeros(n, bool)  # on or after a detour: no yield until the robot leaves the cone
        self.aside = np.zeros((n, 2))  # offset from the path
        self.target = np.zeros((n, 2))  # offset aimed at
        self.via = [np.zeros((0, 2))] * n  # detour corners still to reach, the last on the path
        self.skip = np.zeros(n)  # walk-clock time at which the detour rejoins the path
        self.free = np.full((n, 3), np.nan)  # pose while on a detour (NaN on the path)
        self.anchor = np.full((n, 3), np.nan)  # pose the cone is read from in a yield (NaN: their own)
        self.back = np.full(n, np.nan)  # walk-clock time a person turning back walks back to (NaN: not)
        self.stretch = [np.zeros((0, 2))] * n  # their path from there to where they turned
        self.pose = self._poses()  # (n, 3) x, y, heading now
        self.prev = np.array([pose(p, -dt)[:2] for p in self.people]).reshape(-1, 2)  # one step earlier

    def _poses(self) -> np.ndarray:
        out = np.array([pose(p, c) for p, c in zip(self.people, self.clock, strict=True)]).reshape(-1, 3)
        out[:, :2] += self.aside
        off = np.isfinite(self.free[:, 0])
        out[off] = self.free[off]
        rev = self.back < self.clock  # walking back: facing the way they walk
        out[rev, 2] = np.arctan2(-np.sin(out[rev, 2]), -np.cos(out[rev, 2]))
        return out

    def velocity(self) -> np.ndarray:
        """(n, 2) the last step's displacement over dt."""
        return (self.pose[:, :2] - self.prev) / self.dt

    def ahead(self, robot_pose) -> tuple[np.ndarray, np.ndarray]:
        """Whether the robot's bumper outline reaches into each person's cone, and into it widened by hyst_m
        and hyst_deg (held), each read from the person's anchor if they have one."""
        rim = safety.to_world(_RIM, robot_pose)
        at = np.where(np.isnan(self.anchor), self.pose, self.anchor)
        d = rim[None] - at[:, None, :2]
        off = np.arctan2(d[..., 1], d[..., 0]) - at[:, 2:3]
        off = np.abs(np.arctan2(np.sin(off), np.cos(off)))
        dist, r = np.hypot(d[..., 0], d[..., 1]), self.rule
        cone = (dist <= r.d_m) & (off <= math.radians(r.half_angle_deg))
        held = (dist <= r.d_m + r.hyst_m) & (off <= math.radians(r.half_angle_deg + r.hyst_deg))
        return cone.any(1), held.any(1)

    def clear(self, a, b, robot_pose) -> bool:
        """Whether every point of the straight step from a to b keeps pass_m from the robot's outline."""
        line = route.path(np.array([a, b]), 0.05)
        out = safety.to_world(safety.OUTLINE, robot_pose)
        return safety.point_distance(line, out).min() >= self.rule.pass_m + PED_R

    def frame(self, i: int, robot_pose):
        """Person i's path point, heading and left unit vectors, and the side away from the robot's centre
        (+1 their left, -1 their right, the right on a tie)."""
        h, q = self.pose[i, 2], self.pose[i, :2] - self.aside[i]
        e, u = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        return q, e, u, (1.0 if u @ (np.asarray(robot_pose[:2], float) - q) < 0 else -1.0)

    def side(self, i: int, robot_pose) -> np.ndarray:
        """Person i's offset from their path when aside (2,): away from the robot's centre, or zero when the
        step from the path is not clear."""
        on_path, _, u, away = self.frame(i, robot_pose)
        step = away * u * self.rule.side_m
        line = on_path + np.linspace(0, 1, 9)[:, None] * step
        return step if self.static.clearance(line).min() >= self.rule.wall_clear_m else np.zeros(2)

    def detour(self, i: int, robot_pose) -> np.ndarray | None:
        """Person i's detour corners (3, 2) round the robot, the last their path's point at walk-clock time
        ``skip[i]`` (set here), or None when neither side is free."""
        r, p, at = self.rule, self.people[i], self.pose[i]
        c = r.pass_m + PED_R  # axis to outline
        q, e, u, away = self.frame(i, robot_pose)
        out = safety.to_world(safety.OUTLINE, robot_pose)
        s, lat = (out - q) @ e, (out - q) @ u
        keep = min(c, float(safety.point_distance(at[None, :2], out)[0]))
        others = np.delete(self.pose[:, :2], i, 0)
        for side in (away, -away):
            o = side * ((side * lat).max() + c)
            skip = self.clock[i] + ((s.max() + c) + abs(o)) / p.speed
            corners = np.vstack([q + np.outer([s.min() - c, s.max() + c], e) + o * u, pose(p, skip)[:2]])
            line = route.path(np.vstack([at[:2], corners]), 0.05)
            near = np.hypot(*(line[:, None] - others[None]).T).min(initial=np.inf)
            if (
                self.static.clearance(line).min() >= r.wall_clear_m
                and near >= r.axis_gap_m
                and safety.point_distance(line, out).min() >= keep - 1e-9
            ):
                self.skip[i] = skip
                return corners
        return None

    def walk(self, i: int, robot_pose):
        """Person i walks dt along their detour, standing before its last leg while that is not clear of the
        robot; on reaching its last corner they are back on their path."""
        left, at, via = self.people[i].speed * self.dt, self.free[i, :2].copy(), self.via[i]
        while left > 0 and len(via):
            if len(via) == 1 and not self.clear(at, via[0], robot_pose):
                break
            gap = via[0] - at
            dist = math.hypot(*gap)
            if dist <= left:
                at, left, via = via[0].copy(), left - dist, via[1:]
            else:
                at, left = at + gap * left / dist, 0.0
        self.via[i] = via
        if len(via):
            gap = at - self.free[i, :2]
            self.free[i] = (*at, math.atan2(gap[1], gap[0]) if gap.any() else self.free[i, 2])
        else:  # rejoined: on along the path at walking speed, the step's remainder included
            self.clock[i] = self.skip[i] + left / self.people[i].speed
            self.free[i], self.aside[i], self.target[i] = np.nan, 0.0, 0.0
            self.rate[i], self.stood[i] = 1.0, 0.0

    def stand(self, i: int, robot_pose) -> bool:
        """Person i stands dt more; after wait_s in all they start a detour if a side is free, and after
        wait_s + turn_s with none they turn back (True for either)."""
        r = self.rule
        self.stood[i] += self.dt
        via = self.detour(i, robot_pose) if self.stood[i] >= r.wait_s else None
        if via is not None:  # the walk starts at the next step
            self.via[i], self.free[i], self.passing[i], self.anchor[i] = via, self.pose[i], True, np.nan
            return True
        if self.stood[i] >= r.wait_s + r.turn_s:
            self.turn(i, robot_pose)
            return True
        return False

    def turn(self, i: int, robot_pose):
        """Person i turns back: ``back[i]``, the walk-clock time of the last point of their path behind them
        at least back_m (capsule to outline) from the robot's outline where it stands now, on the leg they
        are on (else the leg's start), and ``stretch[i]``, their path from there to here."""
        p = self.people[i]
        walk = np.hypot(*np.diff(np.asarray(p.path, float), axis=0).T).sum() / p.speed
        since = (p.offset + self.clock[i]) % (walk + p.dwell)  # s since they left the end of the path behind
        self.clock[i] -= max(since - walk, 0.0)  # standing at the far end: the same pose
        span = min(since, walk)
        c = self.clock[i] - np.linspace(0.0, span, max(2, math.ceil(span * p.speed / 0.05) + 1))
        xy = np.array([pose(p, t)[:2] for t in c])
        out = safety.to_world(safety.OUTLINE, robot_pose)
        far = safety.point_distance(xy, out) >= self.rule.back_m + PED_R
        j = int(np.argmax(far)) if far.any() else len(c) - 1
        self.back[i], self.stretch[i], self.stood[i], self.target[i] = c[j], xy[: j + 1], 0.0, 0.0

    def retreat(self, i: int, robot_pose, held: bool):
        """Person i, turning back, walks dt at walking speed first back onto their path (retracing the step
        aside), then back along it, if the step keeps pass_m from the robot's outline; there, or where such a
        step is not clear, they stand until the robot is out of their (anchored, widened) cone, ``held``
        False, and their stretch keeps pass_m from its outline, and then walk on under the yield rule."""
        if self.back[i] < self.clock[i] or self.aside[i].any():
            clock, aside = self.clock[i], self.aside[i].copy()
            dist = math.hypot(*aside)
            if dist > 0:  # the step aside retraced, a segment side() checked against walls and clutter
                aside -= aside * min(1.0, self.people[i].speed * self.dt / dist)
            else:
                clock = max(clock - self.dt, self.back[i])
            if self.clear(self.pose[i, :2], pose(self.people[i], clock)[:2] + aside, robot_pose):
                self.clock[i], self.aside[i] = clock, aside
                return
        out = safety.to_world(safety.OUTLINE, robot_pose)
        if not held and safety.point_distance(self.stretch[i], out).min() >= self.rule.pass_m + PED_R:
            self.back[i], self.stretch[i], self.anchor[i] = np.nan, np.zeros((0, 2)), np.nan

    def step(self, robot_pose) -> np.ndarray:
        """Advance dt with the robot at ``robot_pose`` (x, y, yaw); return the new poses (n, 3)."""
        r, dt = self.rule, self.dt
        ahead, held = self.ahead(robot_pose)
        self.passing &= ahead
        back = np.isfinite(self.back)
        busy = np.array([len(v) > 0 for v in self.via], bool) | back  # detouring or turning back
        may = ~self.passing & ~busy
        self.yielding = np.where(self.yielding, held, ahead) & may
        first = self.yielding & np.isnan(self.anchor[:, 0])
        self.anchor[first] = self.pose[first]
        for i, p in enumerate(self.people):
            if len(self.via[i]):  # on a detour round the robot
                self.walk(i, robot_pose)
                continue
            if back[i]:
                self.retreat(i, robot_pose, held[i])
                continue
            on_path = self.pose[i, :2] - self.aside[i]
            goal = np.zeros(2)  # offset aimed at this step
            if self.yielding[i]:  # slow down, stand, step aside once stopped
                self.rate[i] = max(self.rate[i] - dt / r.stop_s, 0.0)
                if self.rate[i] == 0.0:
                    if self.stood[i] == 0.0:
                        self.target[i] = self.side(i, robot_pose)
                    if self.stand(i, robot_pose):
                        continue
                goal = self.target[i]
            elif not self.aside[i].any():  # on the path: walk on; at full speed this yield is over
                self.rate[i] = min(self.rate[i] + dt / r.stop_s, 1.0)
                if self.rate[i] == 1.0:
                    self.stood[i], self.target[i], self.anchor[i] = 0.0, 0.0, np.nan
            elif not self.clear(self.pose[i, :2], on_path, robot_pose):  # the step back waits
                if self.stand(i, robot_pose):
                    continue
                goal = self.aside[i]
            gap = goal - self.aside[i]
            dist = math.hypot(*gap)
            self.aside[i] += gap * min(1.0, p.speed * dt / dist) if dist > 0 else 0.0
            self.clock[i] += self.rate[i] * dt
        self.prev = self.pose[:, :2].copy()
        self.pose = self._poses()
        return self.pose


def poses(t: float) -> np.ndarray:
    """(n_people, 3) poses of PEOPLE at time t."""
    return np.array([pose(p, t) for p in PEOPLE])


def people_cfgs(people=PEOPLE) -> dict:
    """RigidObjectCfg per person: kinematic capsule, no collision, its own colour (Isaac Lab only)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    out = {}
    for i, p in enumerate(people):
        x, y, _ = pose(p, 0.0)
        out[f"ped_{i}"] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Ped_{i}",
            spawn=sim_utils.CapsuleCfg(
                radius=PED_R,
                height=PED_CYL,
                axis="Z",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=70.0),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=p.rgb),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, PED_Z)),
        )
    return out


def targets(n: int) -> list[str]:
    """Ray-cast target expressions of n people, tracked, one per capsule."""
    return [f"{{ENV_REGEX_NS}}/Ped_{i}" for i in range(n)]


TARGETS = targets(len(PEOPLE))
